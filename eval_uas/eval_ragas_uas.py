import asyncio
import csv
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

from openai import AsyncOpenAI
from ragas.embeddings import embedding_factory
from ragas.llms import llm_factory
from ragas.metrics.collections import AnswerRelevancy, ContextRelevance, Faithfulness

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from uas.chunker import load_and_chunk_uas
from uas.config import (
    EMBEDDING_MODEL,
    FINAL_TOP_K,
    OPENAI_API_KEY,
    OPENAI_BASE_URL,
    RELEVANCE_THRESHOLD,
    UAS_DATA_DIR,
)
from uas.pipeline import ModularChessRAG
from uas.retriever import HybridChessRetriever

GEMINI_OPENAI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
JUDGE_MODEL = "gemini-3.5-flash-lite"


def get_google_api_key() -> str:
    key = os.environ.get("GOOGLE_API_KEY", "").strip()
    if key:
        return key
    try:
        from google.colab import userdata
        key = (userdata.get("GOOGLE_API_KEY") or "").strip()
        if key:
            os.environ["GOOGLE_API_KEY"] = key
            return key
    except Exception:
        pass
    raise RuntimeError("GOOGLE_API_KEY not found in environment or Colab Secrets.")


async def score_with_retry(metric_name: str, coro_fn, max_retries: int = 5) -> tuple[float, str]:
    delay = 12.0
    for attempt in range(1, max_retries + 1):
        try:
            res = await coro_fn()
            val = float(res.value)
            if not math.isfinite(val):
                raise ValueError(f"Non-finite score for {metric_name}: {val}")
            return round(val, 4), ""
        except Exception as exc:
            err_str = str(exc)
            is_rl = ("429" in err_str) or ("rate" in err_str.lower()) or ("resource_exhausted" in err_str.lower())
            if attempt < max_retries:
                wait_s = delay if is_rl else 5.0
                print(f"    [Retry {attempt}/{max_retries}] {metric_name} ({type(exc).__name__}), waiting {wait_s:.0f}s...")
                await asyncio.sleep(wait_s)
                if is_rl:
                    delay = min(delay * 2, 90.0)
            else:
                return float("nan"), f"{metric_name}: {type(exc).__name__}: {err_str[:200]}"
    return float("nan"), f"{metric_name}: max retries exceeded"


def summarize_subset(rows: list[dict], subset_name: str):
    sub = [r for r in rows if (subset_name == "all_25" or r["subset"] == subset_name)]

    def mean_col(col):
        vals = [r[col] for r in sub if isinstance(r[col], float) and math.isfinite(r[col])]
        return (sum(vals) / len(vals) if vals else float("nan")), len(sub) - len(vals)

    fm, fn = mean_col("faithfulness")
    am, an = mean_col("answer_relevancy")
    cm, cn = mean_col("context_relevance")
    avg = (fm + am + cm) / 3.0

    # In-scope source metrics (when scoring core_20 excluding Q20 for fairness, also show all)
    print(f"\n--- SUMMARY: {subset_name} (n={len(sub)}) ---")
    print(f"  Faithfulness      : {fm:.4f} (NaN: {fn})")
    print(f"  Answer Relevancy  : {am:.4f} (NaN: {an})")
    print(f"  Context Relevance : {cm:.4f} (NaN: {cn})")
    print(f"  RAGAS Average     : {avg:.4f}")
    return {"subset": subset_name, "n": len(sub), "faithfulness": round(fm, 4), "answer_relevancy": round(am, 4), "context_relevance": round(cm, 4), "ragas_avg": round(avg, 4)}


async def main_async():
    google_api_key = get_google_api_key()
    testset_path = Path("eval_uas/testset_uas.csv")
    output_csv = Path("eval_uas/ragas_uas_full.csv")

    print("Step 1/3: Chunking, Dual Indexing (BM25 + FAISS), and loading Reranker...")
    chunks = load_and_chunk_uas(UAS_DATA_DIR)
    retriever = HybridChessRetriever(chunks, load_reranker=True)
    rag = ModularChessRAG(
        retriever=retriever,
        mode="full_rerank",
        top_k=FINAL_TOP_K,
        relevance_threshold=RELEVANCE_THRESHOLD,
        use_gate=True,
    )

    with testset_path.open("r", encoding="utf-8") as f:
        test_rows = list(csv.DictReader(f))

    print(f"\nStep 2/3: Running Modular Hybrid Chess-RAG on {len(test_rows)} questions...")
    rag_outputs = []
    for idx, row in enumerate(test_rows, 1):
        t0 = time.time()
        res = rag.answer(row["question"])
        elapsed = time.time() - t0
        gate_lbl = "REFUSED" if res["gated_out"] else "PASS"
        print(f"  [{idx:02d}/{len(test_rows):02d}] {row['id']} ({elapsed:.1f}s) | Gate={gate_lbl} ({res['top_score']:.3f}) | sources={list(dict.fromkeys(res['sources']))}")
        rag_outputs.append(
            {
                "id": row["id"],
                "subset": row["subset"],
                "category": row["category"],
                "question": row["question"],
                "reference": row["reference"],
                "source_file": row["source_file"],
                "intent": ", ".join(res["intent"]),
                "rewritten_query": res["rewritten_query"],
                "gated_out": res["gated_out"],
                "top_score": res["top_score"],
                "retrieved_sources": ", ".join(res["sources"]),
                "answer": res["answer"],
                "contexts": res["contexts"],
            }
        )

    print(f"\nStep 3/3: Evaluating with RAGAS (judge={JUDGE_MODEL}, embeddings={EMBEDDING_MODEL}, max_workers=1)...")
    gemini_client = AsyncOpenAI(
        api_key=google_api_key,
        base_url=GEMINI_OPENAI_BASE_URL,
        max_retries=3,
    )
    judge_llm = llm_factory(
        JUDGE_MODEL,
        client=gemini_client,
        max_tokens=4096,
        reasoning_effort="low",
    )
    ollama_emb_client = AsyncOpenAI(api_key=OPENAI_API_KEY, base_url=OPENAI_BASE_URL)
    judge_embeddings = embedding_factory(provider="openai", model=EMBEDDING_MODEL, client=ollama_emb_client)

    faithfulness_m = Faithfulness(llm=judge_llm)
    relevancy_m = AnswerRelevancy(llm=judge_llm, embeddings=judge_embeddings)
    context_rel_m = ContextRelevance(llm=judge_llm)

    evaluated = []
    for idx, item in enumerate(rag_outputs, 1):
        errors = []

        f_s, f_e = await score_with_retry(
            "faithfulness",
            lambda it=item: faithfulness_m.ascore(
                user_input=it["question"],
                response=it["answer"],
                retrieved_contexts=it["contexts"],
            ),
        )
        if f_e:
            errors.append(f_e)
        await asyncio.sleep(1.2)

        ar_s, ar_e = await score_with_retry(
            "answer_relevancy",
            lambda it=item: relevancy_m.ascore(
                user_input=it["question"],
                response=it["answer"],
            ),
        )
        if ar_e:
            errors.append(ar_e)
        await asyncio.sleep(1.2)

        cr_s, cr_e = await score_with_retry(
            "context_relevance",
            lambda it=item: context_rel_m.ascore(
                user_input=it["question"],
                retrieved_contexts=it["contexts"],
            ),
        )
        if cr_e:
            errors.append(cr_e)
        await asyncio.sleep(1.2)

        print(f"  [{idx:02d}/{len(rag_outputs):02d}] {item['id']} | F={f_s:.4f} | AR={ar_s:.4f} | CR={cr_s:.4f}")
        evaluated.append(
            {
                "id": item["id"],
                "subset": item["subset"],
                "category": item["category"],
                "question": item["question"],
                "reference": item["reference"],
                "source_file": item["source_file"],
                "intent": item["intent"],
                "rewritten_query": item["rewritten_query"],
                "gated_out": item["gated_out"],
                "top_score": item["top_score"],
                "retrieved_sources": item["retrieved_sources"],
                "answer": item["answer"],
                "contexts_json": json.dumps(item["contexts"], ensure_ascii=False),
                "faithfulness": f_s,
                "answer_relevancy": ar_s,
                "context_relevance": cr_s,
                "errors": " ; ".join(errors),
            }
        )

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(evaluated[0].keys()))
        writer.writeheader()
        writer.writerows(evaluated)

    s_core = summarize_subset(evaluated, "core_20")
    s_ext = summarize_subset(evaluated, "extended_5")
    s_all = summarize_subset(evaluated, "all_25")

    with Path("eval_uas/ragas_uas_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(s_core.keys()))
        writer.writeheader()
        writer.writerows([s_core, s_ext, s_all])

    # Backup to Google Drive
    drive_eval = Path("/content/drive/MyDrive/Chess Learning Assistant RAG/Eval_UAS")
    drive_eval.mkdir(parents=True, exist_ok=True)
    for csv_f in Path("eval_uas").glob("*.csv"):
        shutil.copy2(csv_f, drive_eval / csv_f.name)
    print(f"\nSaved & backed up all UAS CSVs to {drive_eval}")


if __name__ == "__main__":
    try:
        asyncio.run(main_async())
    except KeyboardInterrupt:
        print("\nRAGAS evaluation interrupted cleanly.")
