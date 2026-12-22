from dataclasses import dataclass

import numpy as np
import torch
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

from uas.config import (
    BM25_TOP_N,
    DENSE_TOP_N,
    EMBEDDING_MODEL,
    FINAL_TOP_K,
    OPENAI_API_KEY,
    OPENAI_BASE_URL,
    RERANK_CANDIDATES,
    RERANKER_MODEL,
    RRF_K,
)
from uas.query_processor import ProcessedQuery, chess_tokenize


@dataclass
class RetrievedChunk:
    doc: Document
    score: float
    stage: str


class HybridChessRetriever:
    def __init__(self, chunks: list[Document], load_reranker: bool = True):
        self.chunks = chunks
        self.doc_id_map: dict[int, Document] = {}
        corpus_tokens = []
        for idx, doc in enumerate(chunks):
            doc.metadata["chunk_id"] = idx
            self.doc_id_map[idx] = doc
            corpus_tokens.append(chess_tokenize(doc.page_content))

        self.bm25 = BM25Okapi(corpus_tokens)

        self.embeddings = OpenAIEmbeddings(
            model=EMBEDDING_MODEL,
            base_url=OPENAI_BASE_URL,
            api_key=OPENAI_API_KEY,
            check_embedding_ctx_length=False,
        )
        self.vector_db = FAISS.from_documents(chunks, self.embeddings)

        self.reranker = None
        if load_reranker:
            self._ensure_reranker()

    def _ensure_reranker(self):
        if self.reranker is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
            print(f"Loading Cross-Encoder reranker ({RERANKER_MODEL}) on {device}...")
            self.reranker = CrossEncoder(RERANKER_MODEL, device=device)

    def _bm25_search(self, pq: ProcessedQuery, top_n: int) -> list[tuple[int, float]]:
        scores = self.bm25.get_scores(pq.bm25_tokens)
        top_indices = np.argsort(scores)[::-1][:top_n]
        return [(int(i), float(scores[i])) for i in top_indices if scores[i] > 0]

    def _dense_search(self, pq: ProcessedQuery, top_n: int) -> list[tuple[int, float]]:
        results = self.vector_db.similarity_search_with_score(pq.rewritten, k=top_n)
        out = []
        for doc, dist in results:
            cid = doc.metadata["chunk_id"]
            sim = 1.0 / (1.0 + float(dist))
            out.append((cid, sim))
        return out

    def _rrf_fuse(
        self,
        bm25_hits: list[tuple[int, float]],
        dense_hits: list[tuple[int, float]],
        pq: ProcessedQuery,
        rrf_k: int = RRF_K,
    ) -> list[tuple[int, float]]:
        fused: dict[int, float] = {}

        for rank, (cid, _) in enumerate(bm25_hits, 1):
            fused[cid] = fused.get(cid, 0.0) + 1.0 / (rrf_k + rank)

        for rank, (cid, _) in enumerate(dense_hits, 1):
            fused[cid] = fused.get(cid, 0.0) + 1.0 / (rrf_k + rank)

        for cid in list(fused.keys()):
            meta = self.doc_id_map[cid].metadata
            cat = meta.get("category", "")
            auth = meta.get("authority", "")

            if cat in pq.intent_categories:
                fused[cid] += 0.008
            if pq.is_rules_query and auth.startswith("historical_book"):
                fused[cid] -= 0.005
            if pq.is_personal_query and cat == "personal_repertoire":
                fused[cid] += 0.010

        return sorted(fused.items(), key=lambda x: x[1], reverse=True)

    def retrieve(
        self,
        pq: ProcessedQuery,
        mode: str = "full_rerank",
        top_k: int = FINAL_TOP_K,
    ) -> list[RetrievedChunk]:
        if mode == "dense":
            hits = self._dense_search(pq, top_k)
            return [RetrievedChunk(self.doc_id_map[cid], s, "dense") for cid, s in hits]

        if mode == "bm25":
            hits = self._bm25_search(pq, top_k)
            return [RetrievedChunk(self.doc_id_map[cid], s, "bm25") for cid, s in hits]

        bm25_hits = self._bm25_search(pq, BM25_TOP_N)
        dense_hits = self._dense_search(pq, DENSE_TOP_N)
        fused = self._rrf_fuse(bm25_hits, dense_hits, pq)

        if mode == "hybrid_rrf":
            return [RetrievedChunk(self.doc_id_map[cid], s, "hybrid_rrf") for cid, s in fused[:top_k]]

        if mode == "full_rerank":
            self._ensure_reranker()
            candidates = [cid for cid, _ in fused[:RERANK_CANDIDATES]]
            if not candidates:
                return []
            pairs = [(pq.rewritten, self.doc_id_map[cid].page_content) for cid in candidates]
            # CrossEncoder already outputs sigmoid probabilities in [0, 1] for this model
            raw_scores = self.reranker.predict(pairs)
            scored = []
            for cid, raw in zip(candidates, raw_scores):
                prob = float(np.clip(float(raw), 0.0, 1.0))
                meta = self.doc_id_map[cid].metadata
                bonus = 0.0
                if pq.is_personal_query and meta.get("category") == "personal_repertoire":
                    bonus += 0.06
                if pq.is_rules_query and meta.get("authority") == "official_fide_2023":
                    bonus += 0.04
                if pq.is_rules_query and meta.get("authority", "").startswith("historical_book"):
                    bonus -= 0.10
                scored.append((cid, prob, prob + bonus))

            scored.sort(key=lambda x: x[2], reverse=True)
            return [RetrievedChunk(self.doc_id_map[cid], prob, "rerank") for cid, prob, _ in scored[:top_k]]

        raise ValueError(f"Unknown retrieval mode: {mode}")
