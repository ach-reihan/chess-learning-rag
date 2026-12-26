import re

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
from uas.source_links import resolve_source_url

UAS_SYSTEM_PROMPT = """You are a helpful Chess Learning Assistant.
Answer the user's question using the provided context chunks, which are numbered [1], [2], [3], etc.
- Always base your answer strictly on the context; do not invent outside chess facts.
- Cite supporting chunk numbers inline at the end of claims, e.g. [1] or [1][2]. Only use numbers present in the context list.
- For opening/repertoire questions, read the exact move sequence inside `Moves:` (for example, in `1. e4 d5 2. exd5 Nf6`, Black's reply after `2. exd5` is `2...Nf6`).
- For questions about the user's own repertoire ("my", "I play", "how do I answer"), prioritize chunks from `repertoire_personal.txt`.
- For official rules questions, prioritize `official_fide_2023` (`rules_fide.txt`) over historical books.
- Keep your answer accurate and concise.
- Only if the context truly does not contain the answer, reply with this single sentence: "I don't know — this is not covered in the provided knowledge base." """

CITE_RE = re.compile(r"\[(\d+)\]")


def _clean_refusal_tail(text: str) -> str:
    """Remove awkward trailing 'I don't know.' when the model already wrote an explanation."""
    stripped = text.strip()
    if len(stripped) > 80 and re.search(r"\n+\s*I don't know\.?\s*$", stripped, flags=re.IGNORECASE):
        stripped = re.sub(r"\n+\s*I don't know\.?\s*$", "", stripped, flags=re.IGNORECASE).strip()
    return stripped


def _linkify_and_validate_citations(text: str, source_items: list[dict]) -> tuple[str, list[int], list[int]]:
    """Replace valid [n] citations with clickable Markdown links [[n]](url); strip invalid IDs."""
    valid_ids: list[int] = []
    invalid_ids: list[int] = []
    max_id = len(source_items)

    def repl(match: re.Match) -> str:
        num = int(match.group(1))
        if 1 <= num <= max_id:
            if num not in valid_ids:
                valid_ids.append(num)
            url = source_items[num - 1]["url"]
            return f"[[{num}]]({url})"
        if num not in invalid_ids:
            invalid_ids.append(num)
        return ""

    cleaned = _clean_refusal_tail(text)
    linked = CITE_RE.sub(repl, cleaned).strip()
    return linked, valid_ids, invalid_ids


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

        source_items = []
        for idx, h in enumerate(hits, 1):
            src = h.doc.metadata.get("source", "unknown")
            sec = h.doc.metadata.get("section", "")
            url = resolve_source_url(src, sec, h.doc.page_content)
            source_items.append(
                {
                    "id": idx,
                    "source": src,
                    "section": sec,
                    "category": h.doc.metadata.get("category", ""),
                    "score": round(h.score, 4),
                    "url": url,
                    "text": h.doc.page_content,
                }
            )

        if gated_out or not hits:
            msg = "I don't know — this question is outside the chess knowledge base."
            return {
                "answer": msg,
                "answer_linked": msg,
                "contexts": [s["text"] for s in source_items],
                "sources": [s["source"] for s in source_items],
                "scores": [s["score"] for s in source_items],
                "source_items": source_items,
                "valid_citations": [],
                "invalid_citations": [],
                "intent": pq.intent_categories,
                "rewritten_query": pq.rewritten,
                "gated_out": True,
                "top_score": round(top_score, 4),
            }

        formatted_blocks = [f"[{item['id']}] {item['text']}" for item in source_items]
        formatted_context = "\n\n---\n\n".join(formatted_blocks)

        messages = self.prompt.format_messages(
            context=formatted_context,
            question=question,
        )
        raw_ans = self.llm.invoke(messages).content
        linked_ans, valid_ids, invalid_ids = _linkify_and_validate_citations(raw_ans, source_items)

        return {
            "answer": raw_ans,
            "answer_linked": linked_ans,
            "contexts": [s["text"] for s in source_items],
            "sources": [s["source"] for s in source_items],
            "scores": [s["score"] for s in source_items],
            "source_items": source_items,
            "valid_citations": valid_ids,
            "invalid_citations": invalid_ids,
            "intent": pq.intent_categories,
            "rewritten_query": pq.rewritten,
            "gated_out": False,
            "top_score": round(top_score, 4),
        }
