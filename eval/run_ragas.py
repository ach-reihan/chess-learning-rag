import argparse
import asyncio
import csv
import json
import math
import os
import sys
import time
from pathlib import Path

from openai import AsyncOpenAI
from ragas.embeddings import embedding_factory
from ragas.llms import llm_factory
from ragas.metrics.collections import AnswerRelevancy, ContextRelevance, Faithfulness

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import CHUNK_OVERLAP, CHUNK_SIZE, DATA_DIR, EMBEDDING_MODEL, OPENAI_API_KEY, OPENAI_BASE_URL, TOP_K
from app.document_loader import load_and_split_docs
from app.rag_chain import create_rag_chain
from app.vector_store import create_vector_store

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
    raise RuntimeError(
        "GOOGLE_API_KEY not found. Set it in Colab Secrets (GOOGLE_API_KEY) or environment variables."
    )


async def score_with_retry(metric_name: str, coro_fn, max_retries: int = 5) -> tuple[float, str]:
    delay = 10.0
    for attempt in range(1, max_retries + 1):
        try:
            res = await coro_fn()
            val = float(res.value)
            if not math.isfinite(val):
                raise ValueError(f"Non-finite score for {metric_name}: {val}")
            return round(val, 4), ""
        except Exception as exc:
            err_str = str(exc)
            is_rate_limit = ("429" in err_str) or ("rate" in err_str.lower()) or ("resource_exhausted" in err_str.lower())
            if attempt < max_retries:
                wait_s = delay if is_rate_limit else 5.0
                print(f"    [Retry {attempt}/{max_retries}] {metric_name} error ({type(exc).__name__}): waiting {wait_s:.0f}s...")
                await asyncio.sleep(wait_s)
                if is_rate_limit:
                    delay = min(delay * 2, 90.0)
            else:
                return float("nan"), f"{metric_name}: {type(exc).__name__}: {err_str[:200]}"
    return float("nan"), f"{metric_name}: max retries exceeded"


async def evaluate_ragas_async(
    testset_path: Path,
    output_csv: Path,
    chunk_size: int,
    chunk_overlap: int,
    top_k: int,
    limit: int | None,
    sleep_sec: float,
):
    google_api_key = get_google_api_key()

    print(f"Step 1/3: Building FAISS index (chunk_size={chunk_size}, overlap={chunk_overlap}, k={top_k})...")
    chunks = load_and_split_docs(DATA_DIR, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    vector_db = create_vector_store(chunks)
    rag = create_rag_chain(vector_db, k=top_k)
    print(f"Indexed {len(chunks)} chunks.\n")

    with testset_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if limit is not None and limit > 0:
        rows = rows[:limit]

    print(f"Step 2/3: Running Chess RAG generation on {len(rows)} questions...")
    rag_outputs = []
    for idx, row in enumerate(rows, 1):
        t0 = time.time()
        res = rag(row["question"])
        elapsed = time.time() - t0
        unique_srcs = list(dict.fromkeys(res["sources"]))
        print(f"  [{idx:02d}/{len(rows):02d}] {row['id']} ({elapsed:.1f}s) | sources={unique_srcs}")
        rag_outputs.append(
            {
                "id": row["id"],
                "category": row["category"],
                "question": row["question"],
                "reference": row["reference"],
                "source_file": row["source_file"],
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

    ollama_emb_client = AsyncOpenAI(
        api_key=OPENAI_API_KEY,
        base_url=OPENAI_BASE_URL,
    )
    judge_embeddings = embedding_factory(
        provider="openai",
        model=EMBEDDING_MODEL,
        client=ollama_emb_client,
    )

    faithfulness_metric = Faithfulness(llm=judge_llm)
    relevancy_metric = AnswerRelevancy(llm=judge_llm, embeddings=judge_embeddings)
    context_rel_metric = ContextRelevance(llm=judge_llm)

    evaluated_rows = []
    for idx, item in enumerate(rag_outputs, 1):
        errors = []

        f_score, f_err = await score_with_retry(
            "faithfulness",
            lambda it=item: faithfulness_metric.ascore(
                user_input=it["question"],
                response=it["answer"],
                retrieved_contexts=it["contexts"],
            ),
        )
        if f_err:
            errors.append(f_err)
        await asyncio.sleep(sleep_sec)

        ar_score, ar_err = await score_with_retry(
            "answer_relevancy",
            lambda it=item: relevancy_metric.ascore(
                user_input=it["question"],
                response=it["answer"],
            ),
        )
        if ar_err:
            errors.append(ar_err)
        await asyncio.sleep(sleep_sec)

        cr_score, cr_err = await score_with_retry(
            "context_relevance",
            lambda it=item: context_rel_metric.ascore(
                user_input=it["question"],
                retrieved_contexts=it["contexts"],
            ),
        )
        if cr_err:
            errors.append(cr_err)
        await asyncio.sleep(sleep_sec)

        print(
            f"  [{idx:02d}/{len(rag_outputs):02d}] {item['id']} | "
            f"Faithfulness={f_score:.4f} | AnswerRel={ar_score:.4f} | ContextRel={cr_score:.4f}"
        )

        evaluated_rows.append(
            {
                "id": item["id"],
                "category": item["category"],
                "question": item["question"],
                "reference": item["reference"],
                "source_file": item["source_file"],
                "retrieved_sources": item["retrieved_sources"],
                "answer": item["answer"],
                "contexts_json": json.dumps(item["contexts"], ensure_ascii=False),
                "faithfulness": f_score,
                "answer_relevancy": ar_score,
                "context_relevance": cr_score,
                "errors": " ; ".join(errors),
            }
        )

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(evaluated_rows[0].keys()))
        writer.writeheader()
        writer.writerows(evaluated_rows)

    def safe_mean(col: str) -> tuple[float, int]:
        vals = [r[col] for r in evaluated_rows if isinstance(r[col], float) and math.isfinite(r[col])]
        nans = len(evaluated_rows) - len(vals)
        return (sum(vals) / len(vals) if vals else float("nan")), nans

    f_mean, f_nan = safe_mean("faithfulness")
    ar_mean, ar_nan = safe_mean("answer_relevancy")
    cr_mean, cr_nan = safe_mean("context_relevance")

    print("\n=== RAGAS EVALUATION SUMMARY ===")
    print(f"Config            : chunk_size={chunk_size}, overlap={chunk_overlap}, k={top_k}")
    print(f"Samples           : {len(evaluated_rows)}")
    print(f"Faithfulness      : {f_mean:.4f} (NaN: {f_nan})")
    print(f"Answer Relevancy  : {ar_mean:.4f} (NaN: {ar_nan})")
    print(f"Context Relevance : {cr_mean:.4f} (NaN: {cr_nan})")
    print(f"Saved CSV         : {output_csv}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunk-size", type=int, default=CHUNK_SIZE)
    parser.add_argument("--chunk-overlap", type=int, default=CHUNK_OVERLAP)
    parser.add_argument("--top-k", type=int, default=TOP_K)
    parser.add_argument("--limit", type=int, default=0, help="0 = run all questions")
    parser.add_argument("--sleep", type=float, default=1.0, help="Seconds to wait between judge calls")
    parser.add_argument("--output", type=str, default="eval/ragas_baseline.csv")
    args = parser.parse_args()

    asyncio.run(
        evaluate_ragas_async(
            testset_path=Path("eval/testset.csv"),
            output_csv=Path(args.output),
            chunk_size=args.chunk_size,
            chunk_overlap=args.chunk_overlap,
            top_k=args.top_k,
            limit=args.limit if args.limit > 0 else None,
            sleep_sec=args.sleep,
        )
    )


if __name__ == "__main__":
    main()
