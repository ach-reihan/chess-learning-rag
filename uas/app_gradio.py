import sys
import time
from collections import Counter
from pathlib import Path

import gradio as gr
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR))

from uas.chunker import FILE_METADATA_MAP, load_and_chunk_uas
from uas.config import FINAL_TOP_K, RELEVANCE_THRESHOLD, UAS_DATA_DIR
from uas.pipeline import ModularChessRAG
from uas.retriever import HybridChessRetriever
from uas.source_links import FILE_DEFAULT_URLS

print("Loading & chunking data_uas/...")
CHUNKS = load_and_chunk_uas(UAS_DATA_DIR)
CHUNK_COUNTS = Counter(c.metadata["source"] for c in CHUNKS)
TOTAL_FILES = len(list(UAS_DATA_DIR.glob("*.txt")))
TOTAL_KB = sum(p.stat().st_size for p in UAS_DATA_DIR.glob("*.txt")) / 1024.0
TOTAL_CATEGORIES = len({c.metadata.get("category", "general") for c in CHUNKS})

print("Building Dual Index (BM25 + FAISS bge-m3) & loading Reranker...")
RETRIEVER = HybridChessRetriever(CHUNKS, load_reranker=True)
RAG = ModularChessRAG(
    retriever=RETRIEVER,
    mode="full_rerank",
    top_k=FINAL_TOP_K,
    relevance_threshold=RELEVANCE_THRESHOLD,
    use_gate=True,
)
print("Chess Learning Assistant UI ready!")


def _card_row(section_label: str, items: list[str]) -> str:
    parts = []
    for idx, text in enumerate(items):
        parts.append(
            f"""
            <div style="
                border:1px solid var(--border-color-primary, #d1d5db);
                background:var(--block-background-fill, transparent);
                border-radius:8px;
                padding:8px 12px;
                font-size:12.5px;
                font-weight:500;
                color:var(--body-text-color, inherit);
                white-space:nowrap;
            ">{text}</div>
            """
        )
        if idx < len(items) - 1:
            parts.append(
                '<span style="color:var(--body-text-color-subdued, #6b7280);font-size:14px;">&#8594;</span>'
            )
    return f"""
    <div style="margin-top:10px;">
      <div style="
          font-size:11px;
          font-weight:600;
          letter-spacing:0.05em;
          text-transform:uppercase;
          color:var(--body-text-color-subdued, #6b7280);
          margin-bottom:6px;
      ">{section_label}</div>
      <div style="display:flex;flex-wrap:wrap;align-items:center;gap:6px;">
        {"".join(parts)}
      </div>
    </div>
    """


def _processing_box(title: str, detail: str) -> str:
    return f"""
    <div style="
        margin-top:34px;
        margin-bottom:10px;
        padding:16px 18px;
        border:1px solid var(--border-color-primary, #d1d5db);
        background:var(--block-background-fill, transparent);
        border-radius:8px;
    ">
      <div style="font-weight:600;font-size:14px;color:var(--body-text-color, inherit);margin-bottom:6px;">
        {title}
      </div>
      <div style="font-size:13px;color:var(--body-text-color-subdued, #6b7280);line-height:1.5;">
        {detail}
      </div>
    </div>
    """


HEADER_HTML = f"""
<div style="
    padding:10px 4px 18px 4px;
    margin-bottom:12px;
    border-bottom:1px solid var(--border-color-primary, #d1d5db);
">
  <h2 style="margin:0 0 4px 0;color:var(--body-text-color, inherit);font-weight:700;">
    Chess Learning Assistant &mdash; Modular Hybrid RAG
  </h2>
  {_card_row("Architecture", [
      "qwen3.5:9b (Ollama)",
      "BM25 + FAISS (bge-m3)",
      "RRF Fusion",
      "bge-reranker-v2-m3",
      "CRAG Gate (tau = 0.25)",
  ])}
  {_card_row("Workflow", [
      "Data Acquisition (PGN, HTML, TSV, API)",
      "Cleaning &amp; Chunking",
      "Dual Indexing",
      "Retrieval &amp; Generation",
      "RAGAS Evaluation",
  ])}
</div>
"""

PIPELINE_CARDS_HTML = f"""
<div style="margin:6px 0 18px 0;">
  <div style="display:grid;grid-template-columns:repeat(4, minmax(140px, 1fr));gap:10px;margin-bottom:14px;">
    <div style="border:1px solid var(--border-color-primary, #d1d5db);border-radius:8px;padding:12px 14px;background:var(--block-background-fill, transparent);">
      <div style="font-size:11px;text-transform:uppercase;color:var(--body-text-color-subdued, #6b7280);margin-bottom:4px;">Processed Files</div>
      <div style="font-size:20px;font-weight:700;color:var(--body-text-color, inherit);">{TOTAL_FILES}</div>
    </div>
    <div style="border:1px solid var(--border-color-primary, #d1d5db);border-radius:8px;padding:12px 14px;background:var(--block-background-fill, transparent);">
      <div style="font-size:11px;text-transform:uppercase;color:var(--body-text-color-subdued, #6b7280);margin-bottom:4px;">Total Corpus Size</div>
      <div style="font-size:20px;font-weight:700;color:var(--body-text-color, inherit);">{TOTAL_KB:.1f} KB</div>
    </div>
    <div style="border:1px solid var(--border-color-primary, #d1d5db);border-radius:8px;padding:12px 14px;background:var(--block-background-fill, transparent);">
      <div style="font-size:11px;text-transform:uppercase;color:var(--body-text-color-subdued, #6b7280);margin-bottom:4px;">Structured Chunks</div>
      <div style="font-size:20px;font-weight:700;color:var(--body-text-color, inherit);">{len(CHUNKS):,}</div>
    </div>
    <div style="border:1px solid var(--border-color-primary, #d1d5db);border-radius:8px;padding:12px 14px;background:var(--block-background-fill, transparent);">
      <div style="font-size:11px;text-transform:uppercase;color:var(--body-text-color-subdued, #6b7280);margin-bottom:4px;">Categories</div>
      <div style="font-size:20px;font-weight:700;color:var(--body-text-color, inherit);">{TOTAL_CATEGORIES}</div>
    </div>
  </div>
  {_card_row("Data &amp; Retrieval Pipeline", [
      "Raw Sources",
      "Extraction Scripts",
      "Structure-Aware Chunker",
      "BM25 + FAISS (bge-m3)",
      "RRF + bge-reranker-v2-m3",
      "CRAG Gate (tau = 0.25)",
      "qwen3.5:9b",
  ])}
</div>
"""


def _build_corpus_df() -> pd.DataFrame:
    rows = []
    for fp in sorted(UAS_DATA_DIR.glob("*.txt")):
        cat, auth = FILE_METADATA_MAP.get(fp.name, ("general", "reference"))
        rows.append(
            {
                "File": fp.name,
                "Category": cat,
                "Authority": auth,
                "Size (KB)": round(fp.stat().st_size / 1024, 1),
                "Chunks": CHUNK_COUNTS.get(fp.name, 0),
                "Processed Source Link": FILE_DEFAULT_URLS.get(fp.name, ""),
            }
        )
    return pd.DataFrame(rows)


def _load_csv_safe(rel_path: str) -> pd.DataFrame:
    p = BASE_DIR / rel_path
    if p.exists():
        return pd.read_csv(p)
    return pd.DataFrame({"Info": [f"File not found: {rel_path}"]})


def ask_chess(question: str):
    q = (question or "").strip()
    if not q:
        yield (
            "Please enter a chess question first.",
            "*Waiting for question...*",
            "",
            gr.update(value="Ask Assistant", interactive=True),
        )
        return

    # Immediate visual processing indicator with top spacing below Gradio progress bar
    yield (
        _processing_box(
            "Processing your question...",
            "Running query rewriting, BM25 + FAISS hybrid search, Cross-Encoder reranking, and answer generation (qwen3.5:9b).",
        ),
        _processing_box(
            "Status: Processing...",
            "Retrieving top-4 supporting chunks and checking CRAG relevance gate.",
        ),
        "*Retrieving top-4 supporting chunks...*",
        gr.update(value="Processing...", interactive=False),
    )

    t0 = time.time()
    res = RAG.answer(q)
    elapsed = time.time() - t0

    ans_md = res["answer_linked"]

    if res["gated_out"]:
        status_md = (
            f"**Gate Status:** REFUSED (`top_score = {res['top_score']:.4f} < {RELEVANCE_THRESHOLD}`)\n\n"
            f"**Intent:** `{res['intent'] or ['none']}`\n\n"
            f"**Elapsed Time:** `{elapsed:.1f}s` (LLM skipped)"
        )
        sources_md = "*No sources cited because this question is outside the chess knowledge base.*"
        passages_md = "\n\n---\n\n".join(
            f"**[{it['id']}] [{it['source']}]({it['url']})** (score: `{it['score']:.4f}`)\n\n```text\n{it['text'][:600]}\n```"
            for it in res["source_items"]
        )
        yield (
            f"{ans_md}\n\n---\n{sources_md}",
            status_md,
            passages_md,
            gr.update(value="Ask Assistant", interactive=True),
        )
        return

    cited = set(res["valid_citations"])
    src_lines = ["**Processed Sources (Click to Open Exact Line in Repository):**"]
    for it in res["source_items"]:
        mark = " *(cited)*" if it["id"] in cited else ""
        sec_info = f" - {it['section']}" if it["section"] else ""
        src_lines.append(
            f"- **[{it['id']}]** [{it['source']}{sec_info}]({it['url']}) (score: `{it['score']:.3f}`){mark}"
        )
    if res["invalid_citations"]:
        src_lines.append(
            f"\n*Validation note: invalid citation IDs {res['invalid_citations']} were automatically removed.*"
        )

    status_md = (
        f"**Gate Status:** PASS (`top_score = {res['top_score']:.4f} >= {RELEVANCE_THRESHOLD}`)\n\n"
        f"**Intent:** `{res['intent'] or ['general']}`\n\n"
        f"**Rewritten Query:** `{res['rewritten_query']}`\n\n"
        f"**Citation Check:** `{len(res['valid_citations'])} valid / {len(res['invalid_citations'])} invalid`\n\n"
        f"**Elapsed Time:** `{elapsed:.1f}s`"
    )
    passages_md = "\n\n---\n\n".join(
        f"**[{it['id']}] [{it['source']}]({it['url']})** | score: `{it['score']:.4f}`\n\n```text\n{it['text'][:900]}\n```"
        for it in res["source_items"]
    )
    yield (
        f"{ans_md}\n\n---\n" + "\n".join(src_lines),
        status_md,
        passages_md,
        gr.update(value="Ask Assistant", interactive=True),
    )


def preview_file(filename: str) -> str:
    p = UAS_DATA_DIR / filename
    if not p.exists():
        return "File not found."
    url = FILE_DEFAULT_URLS.get(filename, "")
    content = p.read_text(encoding="utf-8", errors="replace")[:3500]
    return f"**Processed file:** [{filename}]({url})\n\n```text\n{content}\n```\n\n*(Showing first 3,500 characters)*"


CORPUS_DF = _build_corpus_df()
FILE_NAMES = sorted(p.name for p in UAS_DATA_DIR.glob("*.txt"))

with gr.Blocks(title="Chess Learning Assistant - Modular Hybrid RAG") as demo:
    gr.HTML(HEADER_HTML)

    with gr.Tabs():
        # TAB 1: CHAT
        with gr.Tab("Chat"):
            with gr.Row():
                with gr.Column(scale=2):
                    q_input = gr.Textbox(
                        label="Chess Question",
                        placeholder="Example: What happens with threefold and fivefold repetition?",
                        lines=2,
                    )
                    ask_btn = gr.Button("Ask Assistant", variant="primary")
                    ans_out = gr.Markdown(label="AI Answer & Processed Sources")
                    gr.Examples(
                        examples=[
                            ["What happens with threefold and fivefold repetition?"],
                            ["In my Scandinavian, what do I play after 1.e4 d5 2.exd5?"],
                            ["Who did Javokhir Sindarov defeat in the 2026 World Chess Championship, and what was the final score?"],
                            ["What is a zwischenzug in chess?"],
                            ["How do I cook fried rice?"],
                        ],
                        inputs=q_input,
                        label="Quick Example Questions",
                    )
                with gr.Column(scale=1):
                    gr.Markdown("### Retrieval & Gate Trace")
                    trace_out = gr.Markdown("*Ask a question to inspect intent, query rewrite, gate status, and latency.*")
                    with gr.Accordion("View Retrieved Evidence (Top-4 Chunks)", open=False):
                        passages_out = gr.Markdown()

            ask_btn.click(
                ask_chess,
                inputs=q_input,
                outputs=[ans_out, trace_out, passages_out, ask_btn],
                show_progress="full",
            )
            q_input.submit(
                ask_chess,
                inputs=q_input,
                outputs=[ans_out, trace_out, passages_out, ask_btn],
                show_progress="full",
            )

        # TAB 2: DATA & PIPELINE
        with gr.Tab("Data & Pipeline"):
            gr.Markdown("### Processed Corpus (`data_uas/`)")
            gr.HTML(PIPELINE_CARDS_HTML)
            gr.Dataframe(value=CORPUS_DF, interactive=False, wrap=True)
            file_dd = gr.Dropdown(choices=FILE_NAMES, value=FILE_NAMES[0], label="Preview Processed File")
            file_preview = gr.Markdown(value=preview_file(FILE_NAMES[0]))
            file_dd.change(preview_file, inputs=file_dd, outputs=file_preview)

        # TAB 3: EVALUATION RESULTS
        with gr.Tab("Evaluation Results"):
            gr.Markdown("### Saved Evaluation Results (`eval/` & `eval_uas/`, No Live API Calls)")
            gr.Markdown("#### 1. Baseline vs Chunking Experiment")
            gr.Dataframe(value=_load_csv_safe("eval/comparison_summary.csv"), interactive=False)
            gr.Markdown("#### 2. Retrieval Ablation (4 Modes)")
            gr.Dataframe(value=_load_csv_safe("eval_uas/retrieval_ablation.csv"), interactive=False)
            gr.Markdown("#### 3. RAGAS Summary (`ragas==0.4.4`, judge: `gemini-3.5-flash-lite`, `NaN: 0`)")
            gr.Dataframe(value=_load_csv_safe("eval_uas/ragas_uas_summary.csv"), interactive=False)
            with gr.Accordion("View Full 25-Question Scores (ragas_uas_full.csv)", open=False):
                full_df = _load_csv_safe("eval_uas/ragas_uas_full.csv")
                keep_cols = [
                    c
                    for c in [
                        "id",
                        "subset",
                        "category",
                        "gated_out",
                        "top_score",
                        "retrieved_sources",
                        "faithfulness",
                        "answer_relevancy",
                        "context_relevance",
                    ]
                    if c in full_df.columns
                ]
                gr.Dataframe(value=full_df[keep_cols] if keep_cols else full_df, interactive=False)

if __name__ == "__main__":
    try:
        demo.launch(share=True, debug=False)
    except KeyboardInterrupt:
        print("\nGradio stopped cleanly.")
    finally:
        demo.close()
