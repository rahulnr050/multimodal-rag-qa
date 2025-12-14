# hybrid_search.py
from typing import List
from collections import defaultdict
from langchain_core.documents import Document


def reciprocal_rank_fusion(
    result_sets: List[List[Document]],
    k: int = 60
) -> List[Document]:
    """
    Combine multiple ranked retrieval lists using Reciprocal Rank Fusion.
    """
    scores = defaultdict(float)

    for docs in result_sets:
        for rank, doc in enumerate(docs):
            scores[id(doc)] += 1 / (k + rank)

    doc_lookup = {id(doc): doc for docs in result_sets for doc in docs}

    ranked_docs = sorted(scores.items(), key=lambda x: x[1], reverse=True)

    return [doc_lookup[doc_id] for doc_id, _ in ranked_docs]


def hybrid_search(db, query: str, k: int = 10) -> List[Document]:
    """
    Perform hybrid retrieval using semantic + keyword-style queries.
    """

    # 1️⃣ Semantic retrieval
    semantic_results = db.similarity_search(query, k=k)

    # 2️⃣ Keyword-biased retrieval
    keyword_results = db.similarity_search(
        f"Important keywords and terms related to: {query}",
        k=k
    )

    # 3️⃣ Fuse using RRF
    fused_results = reciprocal_rank_fusion(
        [semantic_results, keyword_results]
    )

    return fused_results
