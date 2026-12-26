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


def _build_corpus_df() -> pd.DataFrame:
    rows = []
    for fp in sorted(UAS_DATA_DIR.glob("*.txt")):
        cat, auth = FILE_METADATA_MAP.get(fp.name, ("general", "reference"))
        rows.append(
            {
                "File": fp.name,
                "Kategori": cat,
                "Otoritas": auth,
                "Ukuran (KB)": round(fp.stat().st_size / 1024, 1),
                "Jumlah Chunk": CHUNK_COUNTS.get(fp.name, 0),
                "Link Sumber": FILE_DEFAULT_URLS.get(fp.name, ""),
            }
        )
    return pd.DataFrame(rows)


def _load_csv_safe(rel_path: str) -> pd.DataFrame:
    p = BASE_DIR / rel_path
    if p.exists():
        return pd.read_csv(p)
    return pd.DataFrame({"Info": [f"File tidak ditemukan: {rel_path}"]})


def ask_chess(question: str):
    q = (question or "").strip()
    if not q:
        return "Silakan tulis pertanyaan catur terlebih dahulu.", "", ""

    t0 = time.time()
    res = RAG.answer(q)
    elapsed = time.time() - t0

    # Build clickable answer + source list
    ans_md = res["answer_linked"]
    if res["gated_out"]:
        status_md = (
            f"**Status Gate:** DITOLAK (`score = {res['top_score']:.4f} < {RELEVANCE_THRESHOLD}`)\n\n"
            f"**Waktu:** {elapsed:.1f} detik (LLM tidak dipanggil)"
        )
        sources_md = "*Tidak ada sumber digunakan karena pertanyaan di luar topik catur.*"
        passages_md = "\n\n---\n\n".join(
            f"**[{it['id']}] {it['source']}** (skor: `{it['score']:.4f}`)\n\n```text\n{it['text'][:600]}\n```"
            for it in res["source_items"]
        )
        return f"{ans_md}\n\n---\n{sources_md}", status_md, passages_md

    # List clickable sources (prioritize cited ones, fallback to all top-k)
    cited = set(res["valid_citations"])
    src_lines = ["**Sumber yang Bisa Diklik:**"]
    for it in res["source_items"]:
        mark = " *(dikutip)*" if it["id"] in cited else ""
        sec_info = f" — {it['section']}" if it["section"] else ""
        src_lines.append(
            f"- **[{it['id']}]** [{it['source']}{sec_info}]({it['url']}) (skor: `{it['score']:.3f}`){mark}"
        )
    if res["invalid_citations"]:
        src_lines.append(f"\n*Catatan validasi: ID sitasi tidak valid {res['invalid_citations']} dihapus otomatis.*")

    status_md = (
        f"**Status Gate:** LOLOS (`top_score = {res['top_score']:.4f} ≥ {RELEVANCE_THRESHOLD}`)\n\n"
        f"**Intent:** `{res['intent'] or ['umum']}`\n\n"
        f"**Query Rewrite:** `{res['rewritten_query']}`\n\n"
        f"**Validasi Sitasi:** `{len(res['valid_citations'])} valid / {len(res['invalid_citations'])} tidak valid`\n\n"
        f"**Waktu:** {elapsed:.1f} detik"
    )
    passages_md = "\n\n---\n\n".join(
        f"**[{it['id']}] [{it['source']}]({it['url']})** | skor: `{it['score']:.4f}`\n\n```text\n{it['text'][:900]}\n```"
        for it in res["source_items"]
    )
    return f"{ans_md}\n\n---\n" + "\n".join(src_lines), status_md, passages_md


def preview_file(filename: str) -> str:
    p = UAS_DATA_DIR / filename
    if not p.exists():
        return "File tidak ditemukan."
    url = FILE_DEFAULT_URLS.get(filename, "")
    content = p.read_text(encoding="utf-8", errors="replace")[:3500]
    return f"**Sumber asli:** [{url}]({url})\n\n```text\n{content}\n```\n\n*(Menampilkan 3.500 karakter pertama)*"


CORPUS_DF = _build_corpus_df()
FILE_NAMES = sorted(p.name for p in UAS_DATA_DIR.glob("*.txt"))

with gr.Blocks(title="Chess Learning Assistant — RAG (UAS)") as demo:
    gr.HTML(
        """
        <div style="background:#3D5E2A;color:#FFFFFF;padding:16px 20px;border-radius:10px;margin-bottom:10px;">
          <h2 style="margin:0;color:#FFFFFF;">Chess Learning Assistant — Modular Hybrid RAG (UAS)</h2>
          <p style="margin:4px 0 0 0;color:#EEEED2;font-size:14px;">
            qwen3.5:9b (Ollama) &bull; BM25 + FAISS (bge-m3) + RRF &bull; bge-reranker-v2-m3 &bull; CRAG Gate (&tau; = 0.25)
          </p>
        </div>
        """
    )

    with gr.Tabs():
        # TAB 1: CHAT
        with gr.Tab("Chat"):
            with gr.Row():
                with gr.Column(scale=2):
                    q_input = gr.Textbox(
                        label="Pertanyaan Catur (English)",
                        placeholder="Contoh: What happens with threefold and fivefold repetition?",
                        lines=2,
                    )
                    ask_btn = gr.Button("Tanya Asisten", variant="primary")
                    ans_out = gr.Markdown(label="Jawaban AI & Sumber")
                    gr.Examples(
                        examples=[
                            ["What happens with threefold and fivefold repetition?"],
                            ["In my Scandinavian, what do I play after 1.e4 d5 2.exd5?"],
                            ["Who did Javokhir Sindarov defeat in the 2026 World Chess Championship, and what was the final score?"],
                            ["What is a zwischenzug in chess?"],
                            ["How do I cook fried rice?"],
                        ],
                        inputs=q_input,
                        label="Contoh Pertanyaan Cepat",
                    )
                with gr.Column(scale=1):
                    gr.Markdown("### Jejak Retrieval & Gate")
                    trace_out = gr.Markdown()
                    with gr.Accordion("Lihat Potongan Teks Bukti (Top-4 Chunks)", open=False):
                        passages_out = gr.Markdown()

            ask_btn.click(ask_chess, inputs=q_input, outputs=[ans_out, trace_out, passages_out])
            q_input.submit(ask_chess, inputs=q_input, outputs=[ans_out, trace_out, passages_out])

        # TAB 2: DATA & PIPELINE
        with gr.Tab("Data & Pipeline"):
            gr.Markdown(
                f"### Korpus Pengetahuan `data_uas/` — **13 File | {len(CHUNKS)} Structured Chunks**\n"
                "Alur: *Structure-Aware Chunker* → *BM25 + FAISS (`bge-m3`)* → *RRF* → *`bge-reranker-v2-m3`* → *CRAG Gate (`τ=0.25`)* → *`qwen3.5:9b`*."
            )
            gr.Dataframe(value=CORPUS_DF, interactive=False, wrap=True)
            file_dd = gr.Dropdown(choices=FILE_NAMES, value=FILE_NAMES[0], label="Pratinjau Isi File Sumber")
            file_preview = gr.Markdown(value=preview_file(FILE_NAMES[0]))
            file_dd.change(preview_file, inputs=file_dd, outputs=file_preview)

        # TAB 3: HASIL EVALUASI
        with gr.Tab("Hasil Evaluasi"):
            gr.Markdown("### Ringkasan Evaluasi Tersimpan (`eval/` & `eval_uas/`, Tanpa Memanggil API)")
            gr.Markdown("#### 1. Perbandingan Tugas Baseline vs Exp 1")
            gr.Dataframe(value=_load_csv_safe("eval/comparison_summary.csv"), interactive=False)
            gr.Markdown("#### 2. Ablasi Retrieval UAS (4 Mode)")
            gr.Dataframe(value=_load_csv_safe("eval_uas/retrieval_ablation.csv"), interactive=False)
            gr.Markdown("#### 3. Ringkasan Skor RAGAS UAS (`ragas==0.4.4`, judge: `gemini-3.5-flash-lite`, `NaN: 0`)")
            gr.Dataframe(value=_load_csv_safe("eval_uas/ragas_uas_summary.csv"), interactive=False)
            with gr.Accordion("Lihat Skor Lengkap 25 Soal (ragas_uas_full.csv)", open=False):
                full_df = _load_csv_safe("eval_uas/ragas_uas_full.csv")
                keep_cols = [c for c in ["id", "subset", "category", "gated_out", "top_score", "retrieved_sources", "faithfulness", "answer_relevancy", "context_relevance"] if c in full_df.columns]
                gr.Dataframe(value=full_df[keep_cols] if keep_cols else full_df, interactive=False)

if __name__ == "__main__":
    demo.launch(share=True, debug=False)
