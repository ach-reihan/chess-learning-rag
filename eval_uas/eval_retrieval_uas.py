import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from uas.chunker import load_and_chunk_uas
from uas.config import UAS_DATA_DIR
from uas.query_processor import process_query
from uas.retriever import HybridChessRetriever


def compute_metrics(rows: list[dict], subset_filter: str | None = None) -> dict:
    sub = [r for r in rows if (subset_filter is None or r["subset"] == subset_filter)]
    n = len(sub)
    return {
        "n": n,
        "recall@3": sum(r["hit@3"] for r in sub) / n,
        "recall@4": sum(r["hit@4"] for r in sub) / n,
        "recall@5": sum(r["hit@5"] for r in sub) / n,
        "mrr@5": sum(r["rr@5"] for r in sub) / n,
    }


def main():
    testset_path = Path("eval_uas/testset_uas.csv")
    with testset_path.open("r", encoding="utf-8") as f:
        test_rows = list(csv.DictReader(f))

    print(f"Chunking {UAS_DATA_DIR}...")
    chunks = load_and_chunk_uas(UAS_DATA_DIR)
    print(f"Total structured chunks: {len(chunks)}")

    print("Building Dual Index (BM25 + FAISS bge-m3) and loading Cross-Encoder reranker...")
    retriever = HybridChessRetriever(chunks, load_reranker=True)

    modes = ["dense", "bm25", "hybrid_rrf", "full_rerank"]
    summary_rows = []
    full_rerank_details = []
    gate_rows = []

    for mode in modes:
        per_q = []
        for row in test_rows:
            pq = process_query(row["question"])
            hits = retriever.retrieve(pq, mode=mode, top_k=5)
            retrieved_sources = [h.doc.metadata.get("source", "unknown") for h in hits]
            top_score = hits[0].score if hits else 0.0

            if mode == "full_rerank":
                gate_rows.append(
                    {
                        "id": row["id"],
                        "subset": row["subset"],
                        "category": row["category"],
                        "top1_score": round(top_score, 4),
                        "top1_source": retrieved_sources[0] if retrieved_sources else "-",
                        "expected_source": row["source_file"] or "(Out of scope)",
                    }
                )

            expected_raw = row["source_file"].strip()
            if not expected_raw:
                continue

            allowed = {s.strip() for s in expected_raw.split("|") if s.strip()}
            hit3 = int(any(s in allowed for s in retrieved_sources[:3]))
            hit4 = int(any(s in allowed for s in retrieved_sources[:4]))
            hit5 = int(any(s in allowed for s in retrieved_sources[:5]))

            rank = None
            for idx, src in enumerate(retrieved_sources[:5], 1):
                if src in allowed:
                    rank = idx
                    break
            rr = (1.0 / rank) if rank is not None else 0.0

            rec = {
                "id": row["id"],
                "subset": row["subset"],
                "category": row["category"],
                "expected_source": expected_raw,
                "hit@3": hit3,
                "hit@4": hit4,
                "hit@5": hit5,
                "first_rank": rank if rank is not None else "-",
                "rr@5": round(rr, 4),
                "top5_sources": ", ".join(retrieved_sources),
            }
            per_q.append(rec)
            if mode == "full_rerank":
                full_rerank_details.append(rec)

        m_core = compute_metrics(per_q, "core_20")
        m_all = compute_metrics(per_q, None)

        summary_rows.append(
            {
                "mode": mode,
                "core_R@3": round(m_core["recall@3"], 4),
                "core_R@4": round(m_core["recall@4"], 4),
                "core_R@5": round(m_core["recall@5"], 4),
                "core_MRR@5": round(m_core["mrr@5"], 4),
                "all25_R@3": round(m_all["recall@3"], 4),
                "all25_R@4": round(m_all["recall@4"], 4),
                "all25_R@5": round(m_all["recall@5"], 4),
                "all25_MRR@5": round(m_all["mrr@5"], 4),
            }
        )

    print("\n=== RETRIEVAL ABLATION SUMMARY (UAS) ===")
    print(f"{'Mode':12s} | {'Core R@3':8s} {'Core R@4':8s} {'Core R@5':8s} {'Core MRR':8s} | {'All R@3':7s} {'All R@4':7s} {'All R@5':7s} {'All MRR':7s}")
    print("-" * 92)
    for s in summary_rows:
        print(
            f"{s['mode']:12s} | {s['core_R@3']:8.4f} {s['core_R@4']:8.4f} {s['core_R@5']:8.4f} {s['core_MRR@5']:8.4f} | "
            f"{s['all25_R@3']:7.4f} {s['all25_R@4']:7.4f} {s['all25_R@5']:7.4f} {s['all25_MRR@5']:7.4f}"
        )

    print("\n=== FULL RERANK PER-QUESTION (Q01-Q25 IN-SCOPE) ===")
    for r in full_rerank_details:
        print(
            f"{r['id']:4s} {r['category']:11s} {r['expected_source']:33s} "
            f"R@3={r['hit@3']} R@5={r['hit@5']} Rank={str(r['first_rank']):<2s} RR={r['rr@5']:.4f} | {r['top5_sources']}"
        )

    print("\n=== RERANKER TOP-1 SCORES FOR GATE CALIBRATION ===")
    for g in sorted(gate_rows, key=lambda x: x["top1_score"]):
        print(f"  {g['id']:4s} [{g['category']:12s}] score={g['top1_score']:.4f} | top1={g['top1_source']:31s} | exp={g['expected_source']}")

    out_dir = Path("eval_uas")
    for fname, rows in [
        ("retrieval_ablation.csv", summary_rows),
        ("retrieval_full_rerank.csv", full_rerank_details),
        ("gate_scores.csv", gate_rows),
    ]:
        with (out_dir / fname).open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    print("\nSaved CSVs to eval_uas/")


if __name__ == "__main__":
    main()
