from __future__ import annotations

from collections import Counter
import pandas as pd


def top_skills(jobs: pd.DataFrame, n: int = 15) -> pd.DataFrame:
    counter = Counter()
    for skills in jobs["required_skills"].fillna(""):
        for skill in [part.strip() for part in str(skills).split(",") if part.strip()]:
            counter[skill] += 1
    return pd.DataFrame(counter.most_common(n), columns=["skill", "count"])


def salary_distribution(jobs: pd.DataFrame) -> pd.DataFrame:
    bins = [0, 80000, 120000, 160000, 200000, 240000, 10**9]
    labels = ["<80k", "80-120k", "120-160k", "160-200k", "200-240k", "240k+"]
    bucket = pd.cut(pd.to_numeric(jobs["salary_max"], errors="coerce"), bins=bins, labels=labels)
    return bucket.value_counts().sort_index().rename_axis("bucket").reset_index(name="count")


def demand_by_location(jobs: pd.DataFrame, n: int = 12) -> pd.DataFrame:
    return jobs["country"].value_counts().head(n).rename_axis("country").reset_index(name="count")


def seniority_mix(jobs: pd.DataFrame) -> pd.DataFrame:
    return jobs["seniority"].value_counts().rename_axis("seniority").reset_index(name="count")


def top_companies(jobs: pd.DataFrame, n: int = 12) -> pd.DataFrame:
    return jobs["company"].replace("", "—").value_counts().head(n).rename_axis("company").reset_index(name="count")


def top_cities(jobs: pd.DataFrame, n: int = 12) -> pd.DataFrame:
    city = jobs["city"].fillna("").replace("", "Unspecified")
    return city.value_counts().head(n).rename_axis("city").reset_index(name="count")


def contract_mix(jobs: pd.DataFrame) -> pd.DataFrame:
    return jobs["contract_type"].value_counts().rename_axis("contract").reset_index(name="count")


def top_sources(jobs: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    src = jobs["source"].astype(str).str.replace("techmap:", "", regex=False)
    return src.value_counts().head(n).rename_axis("source").reset_index(name="count")


def salary_by_seniority(jobs: pd.DataFrame) -> pd.DataFrame:
    order = ["intern", "junior", "mid", "senior", "staff", "principal"]
    sal = pd.to_numeric(jobs["salary_max"], errors="coerce")
    med = sal.groupby(jobs["seniority"]).median()
    rows = [(s, int(med[s])) for s in order if s in med.index and pd.notna(med[s])]
    return pd.DataFrame(rows, columns=["seniority", "salary"])


def remote_share(jobs: pd.DataFrame) -> pd.DataFrame:
    remote = int(pd.to_numeric(jobs["remote"], errors="coerce").fillna(0).sum())
    return pd.DataFrame({"label": ["Remote", "On-site / Hybrid"],
                         "count": [remote, len(jobs) - remote]})


def sponsorship_share(jobs: pd.DataFrame) -> pd.DataFrame:
    spons = int(pd.to_numeric(jobs["sponsor_h1b"], errors="coerce").fillna(0).sum())
    return pd.DataFrame({"label": ["Sponsors H-1B", "No sponsorship"],
                         "count": [spons, len(jobs) - spons]})


def headline(jobs: pd.DataFrame) -> dict:
    sal = pd.to_numeric(jobs["salary_max"], errors="coerce").dropna()
    return {
        "postings": len(jobs),
        "companies": int(jobs["company"].nunique()),
        "remote_pct": round(100 * pd.to_numeric(jobs["remote"], errors="coerce").fillna(0).mean()),
        "sponsor_pct": round(100 * pd.to_numeric(jobs["sponsor_h1b"], errors="coerce").fillna(0).mean()),
        "median_salary": int(sal.median()) if len(sal) else 0,
    }
