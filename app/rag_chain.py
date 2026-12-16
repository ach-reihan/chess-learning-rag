from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

from app.config import CHAT_MODEL, OPENAI_API_KEY, OPENAI_BASE_URL, TOP_K

SYSTEM_PROMPT = """You are a helpful Chess Learning Assistant.
Answer the question ONLY using the provided context.
If the answer is not in the context, say "I don't know."
Keep your answer accurate, clear, and concise."""


def create_rag_chain(vector_db, k: int = TOP_K):
    llm = ChatOpenAI(
        model=CHAT_MODEL,
        base_url=OPENAI_BASE_URL,
        api_key=OPENAI_API_KEY,
        temperature=0,
        reasoning_effort="none",
    )

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            ("human", "Context:\n{context}\n\nQuestion:\n{question}"),
        ]
    )

    def rag_answer(question: str) -> dict:
        docs = vector_db.similarity_search(question, k=k)
        contexts = [doc.page_content for doc in docs]
        sources = [doc.metadata.get("source", "unknown") for doc in docs]

        formatted_context = "\n\n".join(
            f"[Source: {src}]\n{ctx}" for src, ctx in zip(sources, contexts)
        )

        messages = prompt.format_messages(
            context=formatted_context,
            question=question,
        )
        answer = llm.invoke(messages).content

        return {
            "answer": answer,
            "contexts": contexts,
            "sources": sources,
            "docs": docs,
        }

    return rag_answer
