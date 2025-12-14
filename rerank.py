from typing import List
from langchain_core.documents import Document
from sentence_transformers import SentenceTransformer, util

# Text-only reranker (safe fallback)
_text_model = SentenceTransformer("all-MiniLM-L6-v2")

def rerank_documents(
    query: str,
    docs: List[Document],
    top_k: int = 5
) -> List[Document]:
    if not docs:
        return []

    query_emb = _text_model.encode(query, convert_to_tensor=True)
    doc_embs = _text_model.encode(
        [d.page_content for d in docs],
        convert_to_tensor=True
    )

    scores = util.cos_sim(query_emb, doc_embs)[0]
    ranked = sorted(
        zip(docs, scores),
        key=lambda x: x[1],
        reverse=True
    )

    return [doc for doc, _ in ranked[:top_k]]
