"""Turn raw resume text into a structured ResumeProfile.

Two tiers:
  * Tier A (always): deterministic regex/section parsing.
  * Tier B (if LLM key present): LLM extracts a richer structured JSON, merged
    over Tier A. Falls back silently to Tier A on any failure.

The structured profile drives: form auto-fill, cleaner match queries, and
grounded resume tailoring.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime

from . import llm
from .skills import extract_skills
from .resume_pdf import _GENERIC_TITLES

_SECTION_HEADERS = {
    "experience": r"(work\s+)?experience|employment|professional\s+experience|work\s+history",
    "education": r"education|academic",
    "skills": r"skills|technical\s+skills|technologies|competencies",
    "summary": r"summary|objective|profile|about",
    "projects": r"projects|selected\s+projects",
}
_TITLE_HINTS = ["engineer", "scientist", "analyst", "developer", "manager",
                "consultant", "researcher", "architect", "designer", "intern",
                "specialist", "administrator", "lead", "director"]
_SENIORITY_TITLE = [
    ("principal", r"\bprincipal\b"), ("staff", r"\bstaff\b"),
    ("lead", r"\blead\b|\bhead\b|\bmanager\b|\bdirector\b"),
    ("senior", r"\bsenior\b|\bsr\.?\b"),
    ("intern", r"\bintern\b|\binternship\b"),
    ("junior", r"\bjunior\b|\bjr\.?\b|\bgraduate\b|\bnew grad\b|\bentry\b"),
]


@dataclass
class ResumeProfile:
    raw_text: str = ""
    name: str = ""
    email: str = ""
    summary: str = ""
    skills: list[str] = field(default_factory=list)
    bullets: list[str] = field(default_factory=list)      # accomplishment lines
    experiences: list[dict] = field(default_factory=list)  # {title, company, dates}
    education: list[str] = field(default_factory=list)
    total_years: float = 0.0
    latest_title: str = ""             # most recent JOB title (history)
    target_role: str = ""              # role the candidate is SEEKING (stated or inferred)
    inferred_seniority: str = "mid"
    llm_debug: dict = field(default_factory=dict)   # LLM parse input/output, if used

    def is_empty(self) -> bool:
        return not self.raw_text.strip()


# --------------------------------------------------------------------- Tier A
def _split_sections(text: str) -> dict:
    lines = text.split("\n")
    sections, current = {}, "header"
    sections[current] = []
    for line in lines:
        stripped = line.strip()
        low = stripped.lower()
        matched = None
        if 0 < len(stripped) <= 40:
            for name, pat in _SECTION_HEADERS.items():
                if re.fullmatch(rf"(?:{pat})\s*:?", low):
                    matched = name
                    break
        if matched:
            current = matched
            sections.setdefault(current, [])
        else:
            sections.setdefault(current, []).append(stripped)
    return {k: "\n".join(v).strip() for k, v in sections.items()}


def _years_from_text(text: str) -> float:
    years = [int(y) for y in re.findall(r"\b(?:19|20)\d{2}\b", text)]
    if re.search(r"present|current", text, re.I):
        years.append(datetime.now().year)
    if len(years) >= 2:
        span = max(years) - min(years)
        return float(max(0, min(span, 45)))
    return 0.0


def _bullet_lines(text: str) -> list[str]:
    out = []
    for line in text.split("\n"):
        s = line.strip(" -–•\t")
        if len(s) >= 35 and re.search(r"[a-zA-Z]", s):
            out.append(s[:300])
    return out


def _clean_title(s: str) -> str:
    s = re.split(r"[,|@]| at | - |\s{2,}", s)[0]          # drop company / dates
    s = re.sub(r"\b(?:19|20)\d{2}\b.*$|present.*$", "", s, flags=re.I)
    return s.strip(" -–|").strip()


def _detect_latest_title(text: str) -> str:
    for line in text.split("\n"):
        s = line.strip()
        if 3 < len(s) <= 70 and any(h in s.lower() for h in _TITLE_HINTS):
            return _clean_title(s)
    return ""


_TARGET_PAT = re.compile(
    r"(?:seeking|pursuing|targeting|looking for|aspiring|interested in|"
    r"objective|target\s+role|desired\s+role|career\s+goal)\s*[:\-]?\s+"
    # skip any number of lead-in words before the role itself
    r"(?:(?:a|an|the|to|be|become|position|role|as|of|in|for|career|"
    r"seeking|pursuing|looking|targeting)\s+)*"
    r"([A-Za-z][A-Za-z /&+\-]{2,40}?)"
    r"(?:\s+(?:position|role|opportunity|opening|job)\b|[.,;\n]|$)", re.I)


def _detect_target_role(text: str) -> str:
    """A role the candidate EXPLICITLY states they want (objective/summary)."""
    m = _TARGET_PAT.search(text)
    if m:
        role = _clean_title(m.group(1))
        if role and any(h in role.lower() for h in _TITLE_HINTS):
            return role
    return ""


def _infer_seniority(title: str, years: float) -> str:
    low = title.lower()
    for label, pat in _SENIORITY_TITLE:
        if re.search(pat, low):
            return label
    if years >= 8:
        return "senior"
    if years >= 3:
        return "mid"
    if years >= 1:
        return "junior"
    return "junior"


def parse_with_rules(text: str) -> ResumeProfile:
    sections = _split_sections(text)
    email = (re.search(r"[\w.+-]+@[\w-]+\.[\w.-]+", text) or [None])
    email = email.group(0) if hasattr(email, "group") else ""
    header = sections.get("header", "")
    name = ""
    for line in header.split("\n"):
        s = line.strip()
        if s.lower().strip(":") in _GENERIC_TITLES:   # "Curriculum Vitae" is a label, not a name
            continue
        if 2 <= len(s.split()) <= 4 and re.fullmatch(r"[A-Za-z .'-]+", s):
            name = s
            break
    exp_text = sections.get("experience", "") or text
    total_years = _years_from_text(exp_text) or _years_from_text(text)
    latest_title = _detect_latest_title(exp_text) or _detect_latest_title(text)
    # A stated target is searched in the objective/summary/top of the resume.
    target_role = _detect_target_role(
        " ".join([sections.get("summary", ""), header, text[:800]]))
    return ResumeProfile(
        raw_text=text,
        name=name,
        email=email,
        summary=sections.get("summary", "")[:600],
        skills=extract_skills(text),
        bullets=_bullet_lines(exp_text or text),
        education=[l for l in sections.get("education", "").split("\n") if l.strip()][:4],
        total_years=total_years,
        latest_title=latest_title,
        target_role=target_role,
        inferred_seniority=_infer_seniority(latest_title, total_years),
    )


# --------------------------------------------------------------------- Tier B
_LLM_SYSTEM = ("You extract structured data from resumes. Only use facts present "
               "in the text. Never invent employers, titles, degrees, or numbers.")

_LLM_PROMPT = """Extract a JSON object from this resume with keys:
name, email, summary (<=40 words), skills (array of short tech skills),
latest_title (their most recent JOB title),
target_role (the role the candidate is SEEKING: use the explicitly stated
objective/target if the resume states one, otherwise infer the best-fit target
role from their background and recent title),
total_years (number), inferred_seniority
(one of intern/junior/mid/senior/staff/principal),
experiences (array of {{title, company, dates}}),
education (array of short strings).
Return ONLY the JSON.

RESUME:
{text}"""


def parse_with_llm(text: str, base: ResumeProfile) -> ResumeProfile:
    data = llm.complete_json(_LLM_PROMPT.format(text=text[:6000]), system=_LLM_SYSTEM)
    base.llm_debug = llm.last_call()   # capture input/output for the UI
    if not data:
        return base
    try:
        base.name = data.get("name") or base.name
        base.email = data.get("email") or base.email
        base.summary = (data.get("summary") or base.summary)[:600]
        sk = data.get("skills")
        if isinstance(sk, list) and sk:
            merged = list(dict.fromkeys([str(s).lower() for s in sk] + base.skills))
            base.skills = merged
        base.latest_title = data.get("latest_title") or base.latest_title
        # The LLM is told to use the stated target if present, else infer one —
        # so trust it; the rules value is only a no-LLM fallback.
        base.target_role = data.get("target_role") or base.target_role or ""
        if isinstance(data.get("total_years"), (int, float)):
            base.total_years = float(data["total_years"])
        if data.get("inferred_seniority") in {"intern", "junior", "mid", "senior", "staff", "principal"}:
            base.inferred_seniority = data["inferred_seniority"]
        if isinstance(data.get("experiences"), list):
            base.experiences = [e for e in data["experiences"] if isinstance(e, dict)][:8]
        if isinstance(data.get("education"), list):
            base.education = [str(e) for e in data["education"]][:4] or base.education
    except Exception:
        return base
    return base


def parse_resume(text: str, use_llm: bool = True) -> ResumeProfile:
    if not str(text or "").strip():
        return ResumeProfile()
    base = parse_with_rules(text)
    if use_llm and llm.available():
        base = parse_with_llm(text, base)
    return base
