import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from uas.chunker import load_and_chunk_uas
from uas.config import FINAL_TOP_K, RELEVANCE_THRESHOLD, UAS_DATA_DIR
from uas.pipeline import ModularChessRAG
from uas.retriever import HybridChessRetriever


def main():
    print(f"Loading & structure-aware chunking from {UAS_DATA_DIR}...")
    chunks = load_and_chunk_uas(UAS_DATA_DIR)
    print(f"Total structured chunks: {len(chunks)}")

    print("Building Dual Index (BM25 + FAISS bge-m3) and loading Cross-Encoder reranker...")
    retriever = HybridChessRetriever(chunks, load_reranker=True)
    rag = ModularChessRAG(
        retriever=retriever,
        mode="full_rerank",
        top_k=FINAL_TOP_K,
        relevance_threshold=RELEVANCE_THRESHOLD,
        use_gate=True,
    )

    print("\nModular Hybrid Chess-RAG (UAS) ready! Type 'exit' to quit.\n")
    while True:
        q = input("Question: ").strip()
        if q.lower() == "exit":
            break
        if not q:
            continue
        res = rag.answer(q)
        print(f"  [Intent]   {res['intent']}")
        print(f"  [Rewrite]  {res['rewritten_query']}")
        print(f"  [Gate]     {'REFUSED (below threshold)' if res['gated_out'] else 'PASS'} (top_score={res['top_score']})")
        src_pairs = [f"{s} ({sc:.3f})" for s, sc in zip(res["sources"], res["scores"])]
        print(f"  [Sources]  {', '.join(src_pairs)}")
        print(f"\nAnswer: {res['answer']}\n")


if __name__ == "__main__":
    main()
