import csv
import math
import shutil
from pathlib import Path

EVAL_DIR = Path("/content/chess-learning-rag/eval")
DRIVE_EVAL_DIR = Path("/content/drive/MyDrive/Chess Learning Assistant RAG/Eval")


def read_ragas_metrics(csv_path: Path) -> dict | None:
    if not csv_path.exists():
        return None
    with csv_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return None

    def mean_col(col: str) -> float:
        vals = []
        for r in rows:
            try:
                v = float(r[col])
                if math.isfinite(v):
                    vals.append(v)
            except (ValueError, KeyError):
                pass
        return sum(vals) / len(vals) if vals else float("nan")

    # In-scope source hit rate (using retrieved_sources at that experiment's k)
    in_scope = [r for r in rows if r["source_file"].strip()]
    hits = 0
    for r in in_scope:
        allowed = {s.strip() for s in r["source_file"].split("|") if s.strip()}
        retrieved = {s.strip() for s in r["retrieved_sources"].split(",") if s.strip()}
        if allowed & retrieved:
            hits += 1

    f_mean = mean_col("faithfulness")
    ar_mean = mean_col("answer_relevancy")
    cr_mean = mean_col("context_relevance")
    triad_avg = (f_mean + ar_mean + cr_mean) / 3.0

    return {
        "n": len(rows),
        "source_hit_rate": hits / len(in_scope) if in_scope else float("nan"),
        "faithfulness": f_mean,
        "answer_relevancy": ar_mean,
        "context_relevance": cr_mean,
        "ragas_avg": triad_avg,
    }


def read_retrieval_metrics(csv_path: Path) -> dict | None:
    if not csv_path.exists():
        return None
    with csv_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return None
    n = len(rows)
    return {
        "recall@3": sum(int(r["hit@3"]) for r in rows) / n,
        "recall@5": sum(int(r["hit@5"]) for r in rows) / n,
        "mrr@5": sum(float(r["rr@5"]) for r in rows) / n,
    }


def main():
    experiments = [
        ("Baseline (300/50, k=3)", "ragas_baseline.csv", "retrieval_baseline.csv"),
        ("Exp 1: Chunk 1000/150, k=3", "ragas_exp1_chunk1000.csv", "retrieval_exp1_chunk1000.csv"),
        ("Exp 2: Chunk 300/50, k=5", "ragas_exp2_k5.csv", "retrieval_baseline.csv"),
        ("Exp 3: Chunk 1000/150, k=5", "ragas_exp3_combined.csv", "retrieval_exp1_chunk1000.csv"),
    ]

    summary_rows = []
    print("=== COMPARISON: BASELINE VS EXPERIMENTS ===")
    header = (
        f"{'Experiment':28s} | {'SrcHit@k':8s} | {'R@3':6s} | {'R@5':6s} | {'MRR@5':6s} | "
        f"{'Faith':6s} | {'AnsRel':6s} | {'CtxRel':6s} | {'Avg':6s}"
    )
    print(header)
    print("-" * len(header))

    for label, ragas_file, ret_file in experiments:
        ragas_m = read_ragas_metrics(EVAL_DIR / ragas_file)
        ret_m = read_retrieval_metrics(EVAL_DIR / ret_file)
        if not ragas_m:
            continue
        r3 = ret_m["recall@3"] if ret_m else float("nan")
        r5 = ret_m["recall@5"] if ret_m else float("nan")
        mrr = ret_m["mrr@5"] if ret_m else float("nan")

        print(
            f"{label:28s} | {ragas_m['source_hit_rate']:8.4f} | {r3:6.4f} | {r5:6.4f} | {mrr:6.4f} | "
            f"{ragas_m['faithfulness']:6.4f} | {ragas_m['answer_relevancy']:6.4f} | "
            f"{ragas_m['context_relevance']:6.4f} | {ragas_m['ragas_avg']:6.4f}"
        )

        summary_rows.append(
            {
                "experiment": label,
                "source_hit_at_k": round(ragas_m["source_hit_rate"], 4),
                "recall_at_3": round(r3, 4) if math.isfinite(r3) else "",
                "recall_at_5": round(r5, 4) if math.isfinite(r5) else "",
                "mrr_at_5": round(mrr, 4) if math.isfinite(mrr) else "",
                "faithfulness": round(ragas_m["faithfulness"], 4),
                "answer_relevancy": round(ragas_m["answer_relevancy"], 4),
                "context_relevance": round(ragas_m["context_relevance"], 4),
                "ragas_avg": round(ragas_m["ragas_avg"], 4),
            }
        )

    out_summary = EVAL_DIR / "comparison_summary.csv"
    with out_summary.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)
    print(f"\nSaved comparison table to {out_summary}")

    DRIVE_EVAL_DIR.mkdir(parents=True, exist_ok=True)
    for csv_file in EVAL_DIR.glob("*.csv"):
        shutil.copy2(csv_file, DRIVE_EVAL_DIR / csv_file.name)
    print(f"Backed up all CSV files to {DRIVE_EVAL_DIR}")


if __name__ == "__main__":
    main()
