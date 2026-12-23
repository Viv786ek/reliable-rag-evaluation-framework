"""Initialize and seed the PostgreSQL research database."""

import argparse

from .config import build_runtime
from .data import load_dataset
from .postgres import PostgresStore


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["init-db", "seed"])
    args = parser.parse_args()
    runtime = build_runtime(seed_memory=False)
    store = runtime.retriever.store
    if not isinstance(store, PostgresStore):
        parser.error("Set RAGLAB_BACKEND=postgres and RAGLAB_DATABASE_URL first")
    if args.action == "init-db":
        store.initialize()
        print("Database schema initialized.")
    else:
        documents, _ = load_dataset()
        store.upsert(documents)
        print(f"Upserted {len(documents)} documents.")


if __name__ == "__main__":
    main()
