from itertools import cycle
from threading import Event, Thread

from app.config import CHUNK_OVERLAP, CHUNK_SIZE, DATA_DIR, TOP_K
from app.document_loader import load_and_split_docs
from app.rag_chain import create_rag_chain
from app.vector_store import create_vector_store


def show_loading(stop):
    for frame in cycle("|/-\\"):
        print(f"\r{frame} Processing question...", end="", flush=True)
        if stop.wait(0.1):
            break


def main():
    print(f"Loading documents from {DATA_DIR} (chunk_size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})...")
    chunks = load_and_split_docs(DATA_DIR, chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    unique_files = sorted({doc.metadata.get("source", "unknown") for doc in chunks})
    print(f"Loaded {len(unique_files)} files -> {len(chunks)} chunks: {unique_files}")

    print("Creating FAISS vector store...")
    vector_db = create_vector_store(chunks)

    print(f"Initializing Chess RAG (top-k={TOP_K})...")
    rag = create_rag_chain(vector_db, k=TOP_K)

    print("\nChess Learning Assistant RAG is ready! Type 'exit' to quit.\n")

    while True:
        question = input("Question: ")
        if question.lower() == "exit":
            break

        stop = Event()
        loading = Thread(target=show_loading, args=(stop,), daemon=True)
        loading.start()
        try:
            result = rag(question)
        finally:
            stop.set()
            loading.join()
            print("\r" + " " * 30 + "\r", end="", flush=True)

        unique_sources = list(dict.fromkeys(result["sources"]))
        print(f"\nAnswer: {result['answer']}")
        print(f"Sources: {', '.join(unique_sources)}\n")


if __name__ == "__main__":
    main()
