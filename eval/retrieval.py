import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import CHUNK_OVERLAP, CHUNK_SIZE, DATA_DIR
from app.document_loader import load_and_split_docs
from app.vector_store import create_vector_store


def evaluate_retrieval(
    testset_path: Path,
    chunk_size: int,
    chunk_overlap: int,
    output_csv: Path,
):
    print(f"Building index (chunk_size={chunk_size}, chunk_overlap={chunk_overlap})...")
    chunks = load_and_split_docs(DATA_DIR, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    vector_db = create_vector_store(chunks)
    print(f"Total chunks indexed: {len(chunks)}\n")

    with testset_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    results = []
    for row in rows:
        expected_raw = row["source_file"].strip()
        if not expected_raw:
            continue

        allowed_sources = {s.strip() for s in expected_raw.split("|") if s.strip()}
        docs = vector_db.similarity_search(row["question"], k=5)
        retrieved_sources = [doc.metadata.get("source", "unknown") for doc in docs]

        hit_at_3 = int(any(s in allowed_sources for s in retrieved_sources[:3]))
        hit_at_5 = int(any(s in allowed_sources for s in retrieved_sources[:5]))

        first_rank = None
        for idx, src in enumerate(retrieved_sources[:5], 1):
            if src in allowed_sources:
                first_rank = idx
                break
        rr = (1.0 / first_rank) if first_rank is not None else 0.0

        results.append(
            {
                "id": row["id"],
                "category": row["category"],
                "expected_source": expected_raw,
                "hit@3": hit_at_3,
                "hit@5": hit_at_5,
                "first_rank": first_rank if first_rank is not None else "-",
                "rr@5": round(rr, 4),
                "top5_sources": ", ".join(retrieved_sources),
            }
        )

    n = len(results)
    recall_3 = sum(r["hit@3"] for r in results) / n
    recall_5 = sum(r["hit@5"] for r in results) / n
    mrr_5 = sum(r["rr@5"] for r in results) / n

    print(f"{'ID':4s} {'Cat':11s} {'Expected':24s} {'R@3':3s} {'R@5':3s} {'Rank':4s} {'RR':6s} | Top-5 Retrieved")
    print("-" * 115)
    for r in results:
        print(
            f"{r['id']:4s} {r['category']:11s} {r['expected_source']:24s} "
            f"{r['hit@3']:<3d} {r['hit@5']:<3d} {str(r['first_rank']):<4s} {r['rr@5']:<6.4f} | {r['top5_sources']}"
        )

    print("\n=== RETRIEVAL SUMMARY ===")
    print(f"Evaluated queries : {n} (out-of-scope Q20 excluded)")
    print(f"Recall@3          : {recall_3:.4f} ({recall_3 * 100:.2f}%)")
    print(f"Recall@5          : {recall_5:.4f} ({recall_5 * 100:.2f}%)")
    print(f"MRR@5             : {mrr_5:.4f}")

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    print(f"\nSaved retrieval table to {output_csv}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunk-size", type=int, default=CHUNK_SIZE)
    parser.add_argument("--chunk-overlap", type=int, default=CHUNK_OVERLAP)
    parser.add_argument("--output", type=str, default="eval/retrieval_baseline.csv")
    args = parser.parse_args()

    evaluate_retrieval(
        testset_path=Path("eval/testset.csv"),
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        output_csv=Path(args.output),
    )


if __name__ == "__main__":
    main()
