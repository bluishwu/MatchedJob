import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"

JOBS_CSV = DATA_DIR / "jobs.csv"
EMBEDDINGS_NPY = DATA_DIR / "embeddings.npy"
JOB_IDS_NPY = DATA_DIR / "job_ids.npy"
FAISS_INDEX = DATA_DIR / "jobs_hnsw.faiss"
VECTORIZER_PKL = DATA_DIR / "vectorizer.joblib"   # legacy TF-IDF artifacts (unused by SBERT)
SVD_PKL = DATA_DIR / "svd.joblib"
ENCODER_META = DATA_DIR / "encoder_meta.joblib"   # records which encoder built the index

# Retrieval embedding backend. Sentence-BERT is the default; the model id is
# overridable via the SBERT_MODEL env var (e.g. BAAI/bge-small-en-v1.5).
SBERT_MODEL = os.environ.get("SBERT_MODEL", "all-MiniLM-L6-v2")

DATA_DIR.mkdir(exist_ok=True)
RAW_DIR.mkdir(exist_ok=True)

SKILLS = [
    "python", "sql", "r", "tableau", "power bi", "pyspark", "spark",
    "pandas", "scikit-learn", "pytorch", "tensorflow", "nlp",
    "computer vision", "java", "c++", "kubernetes", "docker", "aws",
    "kafka", "microservices", "mlops", "airflow", "dbt", "statistics",
]

SENIORITY_ORDER = {
    "intern": 0,
    "junior": 1,
    "mid": 2,
    "senior": 3,
    "staff": 4,
    "principal": 5,
}

DEFAULT_WEIGHTS = {
    "semantic": 1.30,
    "skill": 1.10,
    "role": 0.90,
    "salary": 0.45,
    "recency": 0.30,
    "company": 0.35,
    "sponsorship": 0.25,
}
