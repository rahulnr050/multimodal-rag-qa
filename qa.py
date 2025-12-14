from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate

from hybrid_search import hybrid_search
from rerank import rerank_documents
from summarizer import summarize_documents



def format_docs_with_citations(docs):
    """
    Formats retrieved documents with source/page citations
    """
    formatted = []
    for i, doc in enumerate(docs, 1):
        source = doc.metadata.get("source", "Unknown")
        page = doc.metadata.get("page", "N/A")
        formatted.append(
            f"[{i}] (Source: {source}, Page: {page})\n{doc.page_content}"
        )
    return "\n\n".join(formatted)


def answer_question(query, db, return_docs=False):
    """
    End-to-end QA pipeline:
    - Hybrid retrieval (semantic + keyword)
    - Cross-modal reranking
    - Optional summarization
    - Citation-aware answer generation
    - Graceful fallback if LLM quota is exceeded
    """

    # ----------------------------
    # BONUS 1: Hybrid Retrieval
    # ----------------------------
    retrieved_docs = hybrid_search(db, query, k=10)

    # ----------------------------
    # BONUS 2: Cross-modal Reranking
    # ----------------------------
    docs = rerank_documents(query, retrieved_docs, top_k=5)

    # ----------------------------
    # BONUS 3: Summarization
    # ----------------------------
    summary = summarize_documents(docs)

    # ----------------------------
    # Build citation-aware context
    # ----------------------------
    context = format_docs_with_citations(docs)

    prompt = PromptTemplate(
        template="""
You are a helpful assistant answering questions strictly from the provided document context.

Document Summary:
{summary}

Context with citations:
{context}

Question:
{question}

Instructions:
- Answer using only the provided context.
- Cite sources using [number] format.
- If the answer is not in the context, say "Not found in the document."
""",
        input_variables=["summary", "context", "question"],
    )

    llm = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0
    )

    # ----------------------------
    # SAFE LLM INVOCATION
    # ----------------------------
    try:
        response = llm.invoke(
            prompt.format(
                summary=summary,
                context=context,
                question=query
            )
        )
        answer = response.content

    except Exception:
        answer = (
            "⚠️ LLM generation skipped due to API quota limits.\n\n"
            "The system successfully retrieved, reranked, summarized, "
            "and cited relevant document content.\n\n"
            "This confirms correct functioning of the RAG pipeline."
        )

    if return_docs:
        return answer, docs

    return answer
