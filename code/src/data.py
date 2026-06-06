from __future__ import annotations

import json
import re
import pandas as pd
from . import config
from .text import normalize_location, parse_years
from .skills import extract_skills          # rich ~60-skill ontology (was 24-word)



TECH_TITLE_PATTERN = re.compile(
    r"data|analyst|analytics|scientist|machine learning|ml\b|ai\b|"
    r"engineer|developer|software|devops|mlops|platform|backend|"
    r"frontend|full[- ]stack|business intelligence|bi\b|research",
    re.I,
)

TECH_TEXT_KEYWORDS = [
    b"data scientist", b"data analyst", b"machine learning", b"ml engineer",
    b"software engineer", b"software developer", b"data engineer",
    b"analytics engineer", b"business intelligence", b"devops", b"mlops",
    b"applied scientist", b"research scientist", b"python", b"sql",
]

LARGE_COMPANY_HINTS = [
    "fortune 500", "fortune 1000", "global", "enterprise", "publicly traded",
    "microsoft", "google", "amazon", "meta", "apple", "oracle", "ibm",
    "salesforce", "accenture", "deloitte", "cognizant", "walmart",
    "bank of america", "jpmorgan", "capital one", "visa", "mastercard",
]


def _nested_get(obj: dict, path: list[str], default=None):
    current = obj
    for key in path:
        if not isinstance(current, dict):
            return default
        current = current.get(key)
    return default if current is None else current


def _date_value(value) -> str:
    if isinstance(value, dict):
        value = value.get("$date", "")
    return str(value or "")[:10]


def _employment_type(record: dict, text: str) -> str:
    raw = str(_nested_get(record, ["json", "schemaOrg", "employmentType"], "") or "").lower()
    if "intern" in raw:
        return "internship"
    if "contract" in raw or "contractor" in raw:
        return "contract"
    if "temporary" in raw or "temp" in raw:
        return "temporary"
    if "part" in raw:
        return "part-time"
    lowered = text.lower()
    if re.search(r"\bintern(ship)?\b", lowered):
        return "internship"
    if re.search(r"\bcontract(or)?\b|\btemporary\b|\btemp\b", lowered):
        return "contract"
    return "full-time"


def _seniority(title: str, text: str) -> str:
    blob = f"{title} {text[:1000]}".lower()
    if re.search(r"\bprincipal\b", blob):
        return "principal"
    if re.search(r"\bstaff\b", blob):
        return "staff"
    if re.search(r"\bsenior\b|\bsr\.?\b|\blead\b", blob):
        return "senior"
    if re.search(r"\bjunior\b|\bjr\.?\b|\bentry[- ]level\b|\bnew grad\b|\bgraduate\b", blob):
        return "junior"
    if re.search(r"\bintern\b|\binternship\b", blob):
        return "intern"
    return "mid"


def _salary(record: dict):
    base = _nested_get(record, ["json", "schemaOrg", "baseSalary"], {})
    if not isinstance(base, dict):
        return None, None
    value = base.get("value")
    if isinstance(value, dict):
        low = value.get("minValue") or value.get("value")
        high = value.get("maxValue") or value.get("value")
        try:
            return float(low) if low is not None else None, float(high) if high is not None else None
        except (TypeError, ValueError):
            return None, None
    return None, None


def _company_size(company: str, text: str) -> int:
    lowered = f"{company} {text[:1200]}".lower()
    if any(hint in lowered for hint in LARGE_COMPANY_HINTS):
        return 10000
    if re.search(r"\bstartup\b|\bsmall team\b|\bearly stage\b", lowered):
        return 50
    if re.search(r"\bmid[- ]size\b|\bmidmarket\b", lowered):
        return 500
    return 500


def _sponsor_h1b(company_size: int, text: str) -> int:
    lowered = text.lower()
    if re.search(r"no (visa )?sponsor|not sponsor|unable to sponsor|without sponsorship", lowered):
        return 0
    if re.search(r"h-?1b|visa sponsorship|sponsorship available|opt\b|cpt\b", lowered):
        return 1
    return int(company_size >= 10000)


def map_techmap_record(record: dict, index: int) -> dict:
    schema = _nested_get(record, ["json", "schemaOrg"], {}) or {}
    job_location = schema.get("jobLocation", {})
    if isinstance(job_location, list):
        job_location = job_location[0] if job_location else {}
    address = job_location.get("address", {}) if isinstance(job_location, dict) else {}
    if isinstance(address, list):
        address = address[0] if address else {}
    if not isinstance(address, dict) or not address:
        address = record.get("orgAddress") or {}
    if not isinstance(address, dict):
        address = {}
    org = record.get("orgCompany") or {}
    title = (
        record.get("name")
        or _nested_get(record, ["position", "name"], "")
        or schema.get("title", "")
        or ""
    )
    text = str(record.get("text") or schema.get("description") or "")
    company = (
        org.get("nameOrg")
        or org.get("name")
        or _nested_get(schema, ["hiringOrganization", "name"], "")
        or address.get("companyName", "")
        or ""
    )
    salary_min, salary_max = _salary(record)
    company_size = _company_size(company, text)
    country_value = address.get("addressCountry") or address.get("countryCode") or address.get("country") or record.get("sourceCC", "")
    return {
        "job_id": str(_nested_get(record, ["_id", "$oid"], "") or record.get("idInSource") or f"techmap_{index:06d}"),
        "title": str(title)[:220],
        "company": str(company)[:160],
        "company_size": company_size,
        "country": normalize_location(country_value),
        "city": str(address.get("addressLocality") or address.get("city") or "")[:120],
        "remote": int(bool(re.search(r"\bremote\b|work from home|wfh|distributed", text, re.I))),
        "salary_min": salary_min,
        "salary_max": salary_max,
        "contract_type": _employment_type(record, text),
        "seniority": _seniority(str(title), text),
        "min_years": parse_years(text),
        "sponsor_h1b": _sponsor_h1b(company_size, text),
        "required_skills": ", ".join(extract_skills(f"{title} {text}")),
        "posted_date": _date_value(record.get("dateCreated") or schema.get("datePosted")),
        "description": text[:4000],
        "url": str(record.get("url") or schema.get("url") or ""),
        "source": "techmap:" + str(record.get("source", "")),
    }


def load_techmap_json(path: str, n: int = 25000, max_scan: int = 10_000_000) -> pd.DataFrame:
    rows = []
    scanned = 0
    with open(path, "rb") as handle:
        for raw_line in handle:
            scanned += 1
            if scanned > max_scan:
                break
            lowered = raw_line.lower()
            if not any(keyword in lowered for keyword in TECH_TEXT_KEYWORDS):
                continue
            try:
                record = json.loads(raw_line)
            except json.JSONDecodeError:
                continue
            mapped = map_techmap_record(record, scanned)
            if not mapped["title"] or not mapped["description"]:
                continue
            if not TECH_TITLE_PATTERN.search(mapped["title"]):
                continue
            rows.append(mapped)
            if len(rows) >= n:
                break
    if len(rows) < n:
        raise RuntimeError(f"Only found {len(rows)} matching Techmap jobs after scanning {scanned} rows.")
    return pd.DataFrame(rows)


def stream_records(df: pd.DataFrame):
    for record in df.to_dict("records"):
        yield record


def dedup_key(record: dict) -> str:
    return "|".join(
        str(record.get(field, "")).strip().lower()
        for field in ["title", "company", "city", "url"]
    )


def normalize_record(record: dict) -> dict:
    record = dict(record)
    record["country"] = normalize_location(record.get("country", ""))
    record["required_skills"] = ", ".join(extract_skills(
        f"{record.get('required_skills', '')} {record.get('description', '')}"
    ))
    record["min_years"] = int(record.get("min_years") or parse_years(record.get("description", "")))
    record["remote"] = int(record.get("remote") or ("remote" in str(record.get("description", "")).lower()))
    record["company_size"] = int(record.get("company_size") or _company_size(record.get("company", ""), record.get("description", "")))
    record["sponsor_h1b"] = int(record.get("sponsor_h1b") or _sponsor_h1b(record["company_size"], str(record.get("description", ""))))
    return record


def streaming_ingest(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    seen = set()
    rows = []
    dropped = 0
    for record in stream_records(df):
        key = dedup_key(record)
        if key in seen:
            dropped += 1
            continue
        seen.add(key)
        rows.append(normalize_record(record))
    out = pd.DataFrame(rows)
    stats = {
        "received": len(df),
        "duplicates_dropped": dropped,
        "stored": len(out),
        "companies": int(out["company"].nunique()),
    }
    return out, stats


def load_jobs() -> pd.DataFrame:
    if not config.JOBS_CSV.exists():
        raise FileNotFoundError("Missing data/jobs.csv. Run: python build.py --techmap-json <dump>")
    return pd.read_csv(config.JOBS_CSV)
