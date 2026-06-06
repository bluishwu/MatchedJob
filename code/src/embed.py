from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from . import config
from .text import job_document


def _normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (matrix / norms).astype("float32")


# --- Sentence-BERT encoder (primary) -------------------------------------------
_SBERT_CACHE: dict[str, object] = {}


def _load_sbert(model_name: str):
    """Load (and cache) a SentenceTransformer. One copy per worker process."""
    if model_name not in _SBERT_CACHE:
        from sentence_transformers import SentenceTransformer

        _SBERT_CACHE[model_name] = SentenceTransformer(model_name)
    return _SBERT_CACHE[model_name]


class SBertEncoder:
    """Sentence-BERT sentence embeddings, L2-normalized so inner product == cosine.

    No fitting step — the model is pretrained. ``fit`` just warms the model so the
    build and the first query don't pay the load cost twice.
    """

    backend = "sbert"

    def __init__(self, model_name: str | None = None):
        self.model_name = model_name or config.SBERT_MODEL

    def fit(self, texts: list[str]):
        _load_sbert(self.model_name)
        return self

    def encode(self, texts: list[str] | str) -> np.ndarray:
        if isinstance(texts, str):
            texts = [texts]
        model = _load_sbert(self.model_name)
        embeddings = model.encode(
            texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False
        )
        return np.asarray(embeddings, dtype="float32")

    def describe(self) -> str:
        return f"Sentence-BERT ({self.model_name}, L2-normalized)"

    def save(self):
        joblib.dump({"backend": "sbert", "model_name": self.model_name}, config.ENCODER_META)

    @classmethod
    def load(cls):
        return cls(model_name=config.SBERT_MODEL)


# --- TF-IDF + Truncated-SVD encoder (legacy fallback) --------------------------
class DenseEncoder:
    backend = "tfidf"

    def __init__(self, vectorizer=None, svd=None):
        self.vectorizer = vectorizer
        self.svd = svd

    def fit(self, texts: list[str]):
        self.vectorizer = TfidfVectorizer(
            max_features=30000,
            min_df=2,
            stop_words="english",
            ngram_range=(1, 2),
        )
        sparse = self.vectorizer.fit_transform(texts)
        n_components = min(256, max(2, sparse.shape[1] - 1))
        self.svd = TruncatedSVD(n_components=n_components, random_state=42)
        self.svd.fit(sparse)
        return self

    def encode(self, texts: list[str] | str) -> np.ndarray:
        if isinstance(texts, str):
            texts = [texts]
        dense = self.svd.transform(self.vectorizer.transform(texts))
        return _normalize(dense)

    def describe(self) -> str:
        dim = getattr(self.svd, "n_components", "?")
        return f"TF-IDF + Truncated-SVD ({dim}-d, L2-normalized)"

    def save(self):
        joblib.dump({"backend": "tfidf"}, config.ENCODER_META)
        joblib.dump(self.vectorizer, config.VECTORIZER_PKL)
        joblib.dump(self.svd, config.SVD_PKL)

    @classmethod
    def load(cls):
        return cls(
            vectorizer=joblib.load(config.VECTORIZER_PKL),
            svd=joblib.load(config.SVD_PKL),
        )


def make_encoder(backend: str | None = None):
    backend = (backend or "sbert").lower()
    return DenseEncoder() if backend == "tfidf" else SBertEncoder()


def load_encoder():
    """Recreate the encoder that built the live index (records the backend used)."""
    backend = "sbert"
    try:
        backend = joblib.load(config.ENCODER_META).get("backend", "sbert")
    except Exception:
        pass
    return DenseEncoder.load() if backend == "tfidf" else SBertEncoder.load()


def build_embeddings(jobs: pd.DataFrame, backend: str | None = None) -> np.ndarray:
    texts = [job_document(row) for row in jobs.to_dict("records")]
    encoder = make_encoder(backend).fit(texts)
    embeddings = encoder.encode(texts)
    np.save(config.EMBEDDINGS_NPY, embeddings)
    np.save(config.JOB_IDS_NPY, jobs["job_id"].to_numpy())
    try:
        import faiss

        # Metric MUST be set at construction — setting index.metric_type after the
        # fact leaves the graph in L2 space, so search returns L2 distances (which
        # then get clamped away downstream) even though the neighbour order looks right.
        index = faiss.IndexHNSWFlat(embeddings.shape[1], 32, faiss.METRIC_INNER_PRODUCT)
        index.hnsw.efConstruction = 80
        index.add(embeddings)
        faiss.write_index(index, str(config.FAISS_INDEX))
    except Exception as exc:
        print(f"[ann] FAISS HNSW build skipped: {exc}")
    encoder.save()
    return embeddings
