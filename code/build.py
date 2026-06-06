"""Offline build: stream job postings from the Techmap source through the
ingestion → dedup → structured-store pipeline, then build the retrieval index.

    python build.py --techmap-json <path-to-techmap.ndjson> --n 25000
"""
import argparse

from src import config
from src.data import load_techmap_json, streaming_ingest
from src.embed import build_embeddings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--techmap-json", required=True,
                        help="Path to the Techmap NDJSON dump (the external source).")
    parser.add_argument("--n", type=int, default=25000,
                        help="Number of matching postings to ingest.")
    parser.add_argument("--max-scan", type=int, default=10_000_000,
                        help="Max source lines to stream through before stopping.")
    args = parser.parse_args()

    print(f"Streaming up to {args.n:,} job postings from {args.techmap_json} …")
    raw = load_techmap_json(args.techmap_json, n=args.n, max_scan=args.max_scan)
    jobs, stats = streaming_ingest(raw)
    jobs.to_csv(config.JOBS_CSV, index=False)
    embeddings = build_embeddings(jobs)

    print("Build complete")
    print(stats)
    print(f"jobs: {config.JOBS_CSV}")
    print(f"embeddings: {embeddings.shape}")


if __name__ == "__main__":
    main()
