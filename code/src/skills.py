"""Richer skill extraction than the 24-word config list.

A broad canonical vocabulary + alias map, matched with word-boundary regex so
'r' or 'go' don't match inside other words. Used by resume parsing & tailoring;
the ranker keeps its own lightweight path so matching behaviour is unchanged.
"""
from __future__ import annotations

import re

# canonical skill -> list of surface aliases (lowercase)
SKILL_ALIASES = {
    "python": ["python"],
    "r": ["r language", "rstats", "r"],
    "sql": ["sql", "t-sql", "pl/sql"],
    "java": ["java"],
    "scala": ["scala"],
    "c++": ["c++", "cpp"],
    "c": ["c language"],
    "c#": ["c#", "c sharp", ".net", "dotnet"],
    "go": ["golang", "go lang"],
    "rust": ["rust"],
    "javascript": ["javascript", "js", "node", "node.js", "nodejs"],
    "typescript": ["typescript", "ts"],
    "pandas": ["pandas"],
    "numpy": ["numpy"],
    "scikit-learn": ["scikit-learn", "sklearn", "scikit learn"],
    "pytorch": ["pytorch", "torch"],
    "tensorflow": ["tensorflow", "keras"],
    "nlp": ["nlp", "natural language processing"],
    "computer vision": ["computer vision", "opencv", "cv"],
    "deep learning": ["deep learning", "neural network", "neural networks"],
    "machine learning": ["machine learning", "ml"],
    "llm": ["llm", "large language model", "gpt", "transformers", "rag"],
    "statistics": ["statistics", "statistical", "regression", "hypothesis testing"],
    "spark": ["spark", "pyspark", "apache spark"],
    "hadoop": ["hadoop", "mapreduce"],
    "kafka": ["kafka"],
    "airflow": ["airflow"],
    "dbt": ["dbt"],
    "snowflake": ["snowflake"],
    "databricks": ["databricks"],
    "bigquery": ["bigquery", "big query"],
    "redshift": ["redshift"],
    "etl": ["etl", "elt", "data pipeline", "data pipelines"],
    "tableau": ["tableau"],
    "power bi": ["power bi", "powerbi"],
    "looker": ["looker", "looker studio"],
    "excel": ["excel", "vlookup", "pivot table"],
    "aws": ["aws", "amazon web services", "s3", "ec2", "sagemaker", "lambda"],
    "gcp": ["gcp", "google cloud", "vertex ai"],
    "azure": ["azure"],
    "docker": ["docker", "containers"],
    "kubernetes": ["kubernetes", "k8s"],
    "terraform": ["terraform"],
    "ci/cd": ["ci/cd", "cicd", "jenkins", "github actions", "gitlab ci"],
    "microservices": ["microservices", "micro-services"],
    "mlops": ["mlops", "ml ops"],
    "git": ["git", "github", "gitlab", "version control"],
    "rest api": ["rest api", "rest", "fastapi", "flask api"],
    "flask": ["flask"],
    "django": ["django"],
    "react": ["react", "react.js", "reactjs"],
    "data visualization": ["data visualization", "data viz", "dashboard", "dashboards"],
    "a/b testing": ["a/b testing", "ab testing", "experimentation"],
    "mongodb": ["mongodb", "mongo"],
    "postgres": ["postgres", "postgresql"],
    "mysql": ["mysql"],
}

# precompile word-boundary patterns per alias
_PATTERNS = []
for canon, aliases in SKILL_ALIASES.items():
    for alias in aliases:
        esc = re.escape(alias)
        _PATTERNS.append((canon, re.compile(r"(?<![a-z0-9+#.])" + esc + r"(?![a-z0-9+#.])", re.I)))


def extract_skills(text: str) -> list[str]:
    """Return canonical skills present in text, order-stable & de-duplicated."""
    low = str(text or "").lower()
    if not low.strip():
        return []
    found, seen = [], set()
    for canon, pat in _PATTERNS:
        if canon in seen:
            continue
        if pat.search(low):
            found.append(canon)
            seen.add(canon)
    return found


def split_skills_csv(text: str) -> list[str]:
    """Parse a user 'skills' string into canonical skills (alias-aware)."""
    parts = [p.strip() for p in re.split(r"[,;/|]", str(text or "")) if p.strip()]
    out, seen = [], set()
    for part in parts:
        canon = extract_skills(part)
        for c in (canon or [part.lower()]):
            if c not in seen:
                out.append(c)
                seen.add(c)
    return out
