"""Rebuild ONLY the retrieval index from the existing data/jobs.csv — no re-ingest
of the raw Techmap dump. Use this to switch the embedding backend.

    python reembed.py                 # Sentence-BERT (default)
    python reembed.py --backend tfidf # legacy TF-IDF + Truncated-SVD
"""
import argparse
import time

import pandas as pd

from src import config
from src.embed import build_embeddings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", default="sbert", choices=["sbert", "tfidf"],
                        help="Embedding backend to build the index with.")
    args = parser.parse_args()

    jobs = pd.read_csv(config.JOBS_CSV)
    print(f"Loaded {len(jobs):,} jobs from {config.JOBS_CSV}")
    print(f"Encoding with backend={args.backend} …")
    t0 = time.time()
    embeddings = build_embeddings(jobs, backend=args.backend)
    dt = time.time() - t0
    print(f"Done in {dt:.0f}s — embeddings {embeddings.shape} "
          f"({embeddings.shape[0] / dt:.0f} docs/s)")


if __name__ == "__main__":
    main()
