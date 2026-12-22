from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

from uas.config import (
    CHAT_MODEL,
    FINAL_TOP_K,
    OPENAI_API_KEY,
    OPENAI_BASE_URL,
    RELEVANCE_THRESHOLD,
)
from uas.query_processor import process_query
from uas.retriever import HybridChessRetriever

UAS_SYSTEM_PROMPT = """You are a precise Chess Learning Assistant.
Answer the user's question ONLY using the provided context chunks.
Rules:
1. If the answer is NOT explicitly supported by the context, say "I don't know."
2. For questions about the user's own repertoire ("my", "I play", "how do I answer"), prioritize chunks from repertoire_personal.txt.
3. For official rules questions, prioritize official_fide_2023 (rules_fide.txt) over historical books.
4. Keep your answer factual, accurate, and concise. Do not invent facts outside the context."""


class ModularChessRAG:
    def __init__(
        self,
        retriever: HybridChessRetriever,
        mode: str = "full_rerank",
        top_k: int = FINAL_TOP_K,
        relevance_threshold: float = RELEVANCE_THRESHOLD,
        use_gate: bool = True,
    ):
        self.retriever = retriever
        self.mode = mode
        self.top_k = top_k
        self.relevance_threshold = relevance_threshold
        self.use_gate = use_gate

        self.llm = ChatOpenAI(
            model=CHAT_MODEL,
            base_url=OPENAI_BASE_URL,
            api_key=OPENAI_API_KEY,
            temperature=0,
            reasoning_effort="none",
        )
        self.prompt = ChatPromptTemplate.from_messages(
            [
                ("system", UAS_SYSTEM_PROMPT),
                ("human", "Context:\n{context}\n\nQuestion:\n{question}"),
            ]
        )

    def answer(self, question: str) -> dict:
        pq = process_query(question)
        hits = self.retriever.retrieve(pq, mode=self.mode, top_k=self.top_k)

        top_score = hits[0].score if hits else 0.0
        gated_out = (
            self.use_gate
            and self.mode == "full_rerank"
            and top_score < self.relevance_threshold
        )

        if gated_out or not hits:
            return {
                "answer": "I don't know.",
                "contexts": [h.doc.page_content for h in hits],
                "sources": [h.doc.metadata.get("source", "unknown") for h in hits],
                "scores": [round(h.score, 4) for h in hits],
                "intent": pq.intent_categories,
                "rewritten_query": pq.rewritten,
                "gated_out": True,
                "top_score": round(top_score, 4),
            }

        contexts = [h.doc.page_content for h in hits]
        sources = [h.doc.metadata.get("source", "unknown") for h in hits]
        scores = [round(h.score, 4) for h in hits]

        formatted_context = "\n\n---\n\n".join(contexts)
        messages = self.prompt.format_messages(
            context=formatted_context,
            question=question,
        )
        ans = self.llm.invoke(messages).content

        return {
            "answer": ans,
            "contexts": contexts,
            "sources": sources,
            "scores": scores,
            "intent": pq.intent_categories,
            "rewritten_query": pq.rewritten,
            "gated_out": False,
            "top_score": round(top_score, 4),
        }
