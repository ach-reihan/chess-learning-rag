import csv
import shutil
import sys
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from uas.chunker import load_and_chunk_uas

OUT_DIR = Path("/content/chess-learning-rag/eval_uas/diagrams")
DRIVE_DIAG_DIR = Path("/content/drive/MyDrive/Chess Learning Assistant RAG/Eval_UAS/diagrams")
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.9,
})


def draw_box(ax, x, y, w, h, title, subtitle="", facecolor="#EEF2FF", edgecolor="#4F46E5", title_color="#1E293B", fontsize=9.5):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.015,rounding_size=0.02",
        facecolor=facecolor, edgecolor=edgecolor, linewidth=1.6,
    )
    ax.add_patch(box)
    if subtitle:
        ax.text(x + w / 2, y + h * 0.64, title, ha="center", va="center", fontsize=fontsize, fontweight="bold", color=title_color)
        ax.text(x + w / 2, y + h * 0.30, subtitle, ha="center", va="center", fontsize=fontsize - 1.7, color="#334155")
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=fontsize, fontweight="bold", color=title_color)


def draw_arrow(ax, x1, y1, x2, y2, color="#475569", lw=1.6):
    arr = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>,head_length=6,head_width=3.5", color=color, linewidth=lw)
    ax.add_patch(arr)


def make_fig1_comparison():
    fig, ax = plt.subplots(figsize=(13.5, 6.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.5, 0.94, "Evolution of Chess Learning Assistant Architecture: Tugas vs UAS", ha="center", va="center", fontsize=14, fontweight="bold", color="#0F172A")

    # Left panel: Baseline Naive RAG (Tugas)
    p1 = FancyBboxPatch((0.03, 0.08), 0.41, 0.78, boxstyle="round,pad=0.01,rounding_size=0.02", facecolor="#F8FAFC", edgecolor="#94A3B8", linewidth=1.4, linestyle="--")
    ax.add_patch(p1)
    ax.text(0.235, 0.82, "TUGAS: Baseline Naive RAG", ha="center", va="center", fontsize=11.5, fontweight="bold", color="#475569")

    draw_box(ax, 0.075, 0.65, 0.32, 0.11, "8 Text Files (538 KB)", "Fixed Recursive Split (300 / 50) → 2,733 chunks", "#F1F5F9", "#64748B")
    draw_arrow(ax, 0.235, 0.65, 0.235, 0.59, "#64748B")
    draw_box(ax, 0.075, 0.47, 0.32, 0.11, "Dense-Only Vector Store", "FAISS + bge-m3 (top-k = 3)", "#F1F5F9", "#64748B")
    draw_arrow(ax, 0.235, 0.47, 0.235, 0.41, "#64748B")
    draw_box(ax, 0.075, 0.29, 0.32, 0.11, "LLM Generator (qwen3.5:9b)", "Strict context prompt (no gate, no rerank)", "#F1F5F9", "#64748B")
    draw_arrow(ax, 0.235, 0.29, 0.235, 0.23, "#64748B")
    draw_box(ax, 0.075, 0.12, 0.32, 0.10, "Core-20 Result", "R@3=0.7895 | MRR@5=0.7386 | RAGAS Avg=0.7756", "#FEE2E2", "#DC2626", "#991B1B")

    # Right panel: Proposed Modular Hybrid Chess-RAG (UAS)
    p2 = FancyBboxPatch((0.50, 0.08), 0.47, 0.78, boxstyle="round,pad=0.01,rounding_size=0.02", facecolor="#F0F9FF", edgecolor="#0284C7", linewidth=1.8)
    ax.add_patch(p2)
    ax.text(0.735, 0.82, "UAS: Proposed Modular Hybrid Chess-RAG", ha="center", va="center", fontsize=11.5, fontweight="bold", color="#0369A1")

    draw_box(ax, 0.54, 0.67, 0.39, 0.10, "13 Enriched Files (975 KB) + Structure-Aware Chunker", "PGN blocks intact | FIDE clauses | ECO groups → 2,039 chunks", "#E0F2FE", "#0284C7", fontsize=8.8)
    draw_arrow(ax, 0.735, 0.67, 0.735, 0.625, "#0284C7")
    draw_box(ax, 0.54, 0.525, 0.39, 0.095, "Query Rewriter + Intent Router (Ma et al., 2023)", "Synonym bridge (threefold↔three times) & move spacing", "#EEF2FF", "#4F46E5", fontsize=8.8)
    draw_arrow(ax, 0.735, 0.525, 0.735, 0.48, "#0284C7")
    draw_box(ax, 0.54, 0.38, 0.185, 0.095, "BM25 (Lexical)", "Chess-aware tokens (n=20)", "#FEF3C7", "#D97706", fontsize=8.5)
    draw_box(ax, 0.745, 0.38, 0.185, 0.095, "FAISS (Dense)", "bge-m3 embeddings (n=20)", "#DCFCE7", "#16A34A", fontsize=8.5)
    draw_arrow(ax, 0.632, 0.38, 0.70, 0.335, "#0284C7")
    draw_arrow(ax, 0.837, 0.38, 0.77, 0.335, "#0284C7")
    draw_box(ax, 0.54, 0.24, 0.39, 0.09, "RRF Fusion → bge-reranker-v2-m3 → CRAG Gate", "Cormack 2009 | Nogueira 2019 | Yan 2024 (τ = 0.25)", "#EDE9FE", "#7C3AED", fontsize=8.5)
    draw_arrow(ax, 0.735, 0.24, 0.735, 0.20, "#0284C7")
    draw_box(ax, 0.54, 0.105, 0.39, 0.09, "qwen3.5:9b (≤9B) | Core-20 Result", "R@3=0.9474 | MRR@5=0.8596 | RAGAS Avg=0.8540", "#DCFCE7", "#15803D", "#14532D", fontsize=8.8)

    # Big arrow between panels
    draw_arrow(ax, 0.445, 0.47, 0.495, 0.47, "#0369A1", lw=3.0)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig1_architecture_comparison.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def make_fig2_pipeline():
    fig, ax = plt.subplots(figsize=(14, 7.0))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.5, 0.95, "Modular Hybrid Chess-RAG: Offline Indexing & Online Query Pipeline", ha="center", va="center", fontsize=14, fontweight="bold", color="#0F172A")

    # Offline lane
    lane1 = FancyBboxPatch((0.025, 0.55), 0.95, 0.33, boxstyle="round,pad=0.01,rounding_size=0.02", facecolor="#F8FAFC", edgecolor="#64748B", linewidth=1.3)
    ax.add_patch(lane1)
    ax.text(0.045, 0.845, "1. OFFLINE INDEXING PIPELINE", ha="left", va="center", fontsize=10.5, fontweight="bold", color="#334155")

    draw_box(ax, 0.045, 0.62, 0.17, 0.17, "Knowledge Sources", "FIDE 2023 | PGN Studies\nWiki Tactics/Endgame\nWCC 2023-26 | Glossary", "#E0F2FE", "#0284C7", fontsize=8.3)
    draw_arrow(ax, 0.215, 0.705, 0.255, 0.705)
    draw_box(ax, 0.255, 0.62, 0.19, 0.17, "Structure-Aware\nChunker", "PGN: 1 block/chunk\nFIDE: clause grouping\nECO: 12 lines/chunk", "#EEF2FF", "#4F46E5", fontsize=8.3)
    draw_arrow(ax, 0.445, 0.705, 0.485, 0.705)
    draw_box(ax, 0.485, 0.62, 0.18, 0.17, "Metadata & Prefix\nEnrichment", "source | category\nauthority | section\n(Gao et al., 2024)", "#F3E8FF", "#9333EA", fontsize=8.3)
    draw_arrow(ax, 0.665, 0.74, 0.715, 0.77)
    draw_arrow(ax, 0.665, 0.67, 0.715, 0.64)
    draw_box(ax, 0.715, 0.72, 0.23, 0.10, "BM25 Lexical Index", "rank-bm25 (chess tokenizer)", "#FEF3C7", "#D97706", fontsize=8.3)
    draw_box(ax, 0.715, 0.59, 0.23, 0.10, "FAISS Dense Index", "bge-m3 1024-d (Chen 2024)", "#DCFCE7", "#16A34A", fontsize=8.3)

    # Online lane
    lane2 = FancyBboxPatch((0.025, 0.08), 0.95, 0.41, boxstyle="round,pad=0.01,rounding_size=0.02", facecolor="#F0F9FF", edgecolor="#0284C7", linewidth=1.3)
    ax.add_patch(lane2)
    ax.text(0.045, 0.455, "2. ONLINE QUERY, RETRIEVAL, RERANKING & GENERATION PIPELINE", ha="left", va="center", fontsize=10.5, fontweight="bold", color="#0369A1")

    draw_box(ax, 0.04, 0.22, 0.105, 0.15, "User Query", "e.g., threefold\nor 1.e4 d5", "#FFFFFF", "#334155", fontsize=8.2)
    draw_arrow(ax, 0.145, 0.295, 0.175, 0.295)
    draw_box(ax, 0.175, 0.22, 0.145, 0.15, "Query Rewriter\n& Intent Router", "Synonyms + moves\n(Ma et al., 2023)", "#EEF2FF", "#4F46E5", fontsize=8.0)
    draw_arrow(ax, 0.32, 0.295, 0.35, 0.295)
    draw_box(ax, 0.35, 0.22, 0.14, 0.15, "Hybrid Search\n+ RRF Fusion", "BM25(20)+FAISS(20)\n(Cormack 2009)", "#FEF3C7", "#D97706", fontsize=8.0)
    draw_arrow(ax, 0.49, 0.295, 0.52, 0.295)
    draw_box(ax, 0.52, 0.22, 0.145, 0.15, "Cross-Encoder\nReranker", "bge-reranker-v2-m3\n(Nogueira 2019)", "#EDE9FE", "#7C3AED", fontsize=8.0)
    draw_arrow(ax, 0.665, 0.295, 0.695, 0.295)
    draw_box(ax, 0.695, 0.22, 0.115, 0.15, "CRAG Gate\n(τ = 0.25)", "Score ≥ τ?\n(Yan 2024)", "#FFE4E6", "#E11D48", fontsize=8.0)

    # Gate branches
    draw_arrow(ax, 0.81, 0.315, 0.84, 0.315, "#16A34A")
    draw_box(ax, 0.84, 0.24, 0.12, 0.15, "qwen3.5:9b\n(Ollama)", "Grounded ans\n+ citations", "#DCFCE7", "#15803D", fontsize=8.0)
    draw_arrow(ax, 0.752, 0.22, 0.752, 0.165, "#DC2626")
    draw_box(ax, 0.675, 0.105, 0.155, 0.06, "Refuse: \"I don't know.\"", "", "#FEE2E2", "#DC2626", "#991B1B", fontsize=8.0)
    ax.text(0.79, 0.19, "No (<0.25)", fontsize=7.5, color="#DC2626", fontweight="bold")
    ax.text(0.815, 0.335, "Yes", fontsize=7.5, color="#15803D", fontweight="bold")

    # Dashed connector from indexes to Hybrid Search
    ax.annotate("", xy=(0.42, 0.37), xytext=(0.83, 0.59), arrowprops=dict(arrowstyle="-|>", linestyle="--", color="#64748B", lw=1.2, connectionstyle="angle,angleA=-90,angleB=0,rad=8"))

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig2_uas_pipeline.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def make_fig3_corpus():
    chunks = load_and_chunk_uas("/content/chess-learning-rag/data_uas")
    counts = Counter(c.metadata["source"] for c in chunks)
    new_files = {
        "champions_matches_2023_2026.txt",
        "glossary_terms.txt",
        "openings_extended.txt",
        "tactics_strategy_extended.txt",
        "endgame_extended.txt",
    }

    items = sorted(counts.items(), key=lambda x: x[1])
    labels = [k for k, _ in items]
    values = [v for _, v in items]
    colors = ["#0284C7" if lbl in new_files else "#64748B" for lbl in labels]

    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    bars = ax.barh(labels, values, color=colors, edgecolor="none", height=0.68)
    for bar, v in zip(bars, values):
        ax.text(v + 4, bar.get_y() + bar.get_height() / 2, str(v), va="center", fontsize=8.8, fontweight="bold", color="#1E293B")

    ax.set_xlabel("Number of Structured Chunks", fontsize=10.5, fontweight="bold")
    ax.set_title(f"UAS Corpus Distribution: {len(chunks)} Structure-Aware Chunks across 13 Files (975.1 KB)", fontsize=12, fontweight="bold", pad=12)
    ax.set_xlim(0, max(values) * 1.16)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    from matplotlib.patches import Patch
    ax.legend(handles=[
        Patch(color="#64748B", label="Base 8 Files (from Tugas)"),
        Patch(color="#0284C7", label="Extended 5 Files (added for UAS)"),
    ], loc="lower right", frameon=True)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig3_corpus_distribution.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def make_fig4_retrieval_ablation():
    with open("/content/chess-learning-rag/eval/comparison_summary.csv", encoding="utf-8") as f:
        base_row = list(csv.DictReader(f))[0]
    with open("/content/chess-learning-rag/eval_uas/retrieval_ablation.csv", encoding="utf-8") as f:
        abl = list(csv.DictReader(f))

    labels = ["Tugas\nBaseline", "UAS\ndense", "UAS\nbm25", "UAS\nhybrid_rrf", "UAS\nfull_rerank"]
    r3 = [float(base_row["recall_at_3"])] + [float(r["core_R@3"]) for r in abl]
    r5 = [float(base_row["recall_at_5"])] + [float(r["core_R@5"]) for r in abl]
    mrr = [float(base_row["mrr_at_5"])] + [float(r["core_MRR@5"]) for r in abl]

    x = np.arange(len(labels))
    w = 0.25

    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    b1 = ax.bar(x - w, r3, w, label="Recall@3", color="#3B82F6")
    b2 = ax.bar(x, r5, w, label="Recall@5", color="#10B981")
    b3 = ax.bar(x + w, mrr, w, label="MRR@5", color="#8B5CF6")

    for bars in [b1, b2, b3]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.012, f"{h:.3f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.8, fontweight="bold")
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score (0–1)", fontsize=10.5, fontweight="bold")
    ax.set_title("Retrieval Ablation Study on Core-20 Questions (19 In-Scope)", fontsize=12.5, fontweight="bold", pad=12)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", ncol=3, frameon=True)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig4_retrieval_ablation.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def make_fig5_ragas_and_gate():
    with open("/content/chess-learning-rag/eval/comparison_summary.csv", encoding="utf-8") as f:
        tugas_base = list(csv.DictReader(f))[0]
    with open("/content/chess-learning-rag/eval_uas/ragas_uas_summary.csv", encoding="utf-8") as f:
        uas_sum = {r["subset"]: r for r in csv.DictReader(f)}
    with open("/content/chess-learning-rag/eval_uas/gate_scores.csv", encoding="utf-8") as f:
        gates = sorted(csv.DictReader(f), key=lambda r: float(r["top1_score"]))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.5), gridspec_kw={"width_ratios": [1.05, 1.25]})

    # Left panel: RAGAS comparison
    metrics = ["Faithfulness", "Answer\nRelevancy", "Context\nRelevance", "RAGAS\nAverage"]
    cols = ["faithfulness", "answer_relevancy", "context_relevance", "ragas_avg"]
    v_tugas = [float(tugas_base[c]) for c in cols]
    v_core = [float(uas_sum["core_20"][c]) for c in cols]
    v_all = [float(uas_sum["all_25"][c]) for c in cols]

    x = np.arange(len(metrics))
    w = 0.25
    b1 = ax1.bar(x - w, v_tugas, w, label="Tugas Baseline (n=20)", color="#94A3B8")
    b2 = ax1.bar(x, v_core, w, label="UAS Core-20 (n=20)", color="#0284C7")
    b3 = ax1.bar(x + w, v_all, w, label="UAS All-25 (n=25)", color="#10B981")
    for bars in [b1, b2, b3]:
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.012, f"{h:.3f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(metrics, fontsize=9.2, fontweight="bold")
    ax1.set_ylim(0, 1.12)
    ax1.set_ylabel("RAGAS Score (0–1)", fontsize=10, fontweight="bold")
    ax1.set_title("RAGAS Score Comparison: Tugas vs UAS", fontsize=11.5, fontweight="bold", pad=10)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower right", fontsize=8.0, frameon=True)

    # Right panel: CRAG Gate Calibration
    g_ids = [r["id"] for r in gates]
    g_scores = [float(r["top1_score"]) for r in gates]
    g_colors = ["#DC2626" if r["category"] == "Out of scope" else "#0284C7" for r in gates]
    ax2.barh(g_ids, g_scores, color=g_colors, height=0.72)
    ax2.axvline(0.25, color="#DC2626", linestyle="--", linewidth=1.8, label="Gate Threshold τ = 0.25")
    ax2.text(0.03, 0.05, "REFUSED\n(0.0014)", color="#DC2626", fontsize=7.8, fontweight="bold", va="bottom")
    ax2.set_xlim(0, 1.08)
    ax2.set_xlabel("bge-reranker-v2-m3 Probability Score (0–1)", fontsize=10, fontweight="bold")
    ax2.set_title("CRAG Relevance Gate Separation (Q01–Q25)", fontsize=11.5, fontweight="bold", pad=10)
    ax2.tick_params(axis="y", labelsize=7.5)
    ax2.grid(axis="x", linestyle="--", alpha=0.4)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="lower right", fontsize=8.5, frameon=True)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig5_ragas_and_gate.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    make_fig1_comparison()
    make_fig2_pipeline()
    make_fig3_corpus()
    make_fig4_retrieval_ablation()
    make_fig5_ragas_and_gate()

    DRIVE_DIAG_DIR.mkdir(parents=True, exist_ok=True)
    for png in sorted(OUT_DIR.glob("*.png")):
        shutil.copy2(png, DRIVE_DIAG_DIR / png.name)
        print(f"[OK] {png.name} ({png.stat().st_size // 1024} KB)")
    print(f"\nAll diagrams saved & backed up to {DRIVE_DIAG_DIR}")


if __name__ == "__main__":
    main()
