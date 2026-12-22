import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parents[1]
load_dotenv(BASE_DIR / ".env")

OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "http://localhost:11434/v1")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY") or "ollama"
CHAT_MODEL = os.getenv("CHAT_MODEL", "qwen3.5:9b")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "bge-m3")
RERANKER_MODEL = os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-v2-m3")

UAS_DATA_DIR = BASE_DIR / "data_uas"
UAS_INDEX_DIR = BASE_DIR / "uas_index"

# Retrieval & Fusion Hyperparameters
BM25_TOP_N = 20
DENSE_TOP_N = 20
RRF_K = 60
RERANK_CANDIDATES = 20
FINAL_TOP_K = 4

# CRAG-inspired lightweight relevance gate (true Cross-Encoder sigmoid score in [0, 1])
RELEVANCE_THRESHOLD = 0.25
