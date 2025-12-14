import time


def evaluate_retrieval(db, queries, k=5):
    """
    Simple CLI-based evaluation for retrieval performance.

    Metrics:
    - Number of documents retrieved
    - Retrieval latency (seconds)

    Args:
        db: Vector store instance
        queries: List of test queries
        k: Number of documents to retrieve

    Returns:
        List of metric dictionaries
    """

    results = []

    print("\n--- Running Retrieval Evaluation ---\n")

    for q in queries:
        start_time = time.time()

        docs = db.similarity_search(q, k=k)

        latency = time.time() - start_time

        results.append({
            "query": q,
            "docs_retrieved": len(docs),
            "latency_sec": round(latency, 3)
        })

    return results


def print_metrics(metrics):
    """
    Pretty CLI output for evaluation results
    """
    print("\n--- Evaluation Results ---")
    for m in metrics:
        print(
            f"Query: {m['query']}\n"
            f"Docs Retrieved: {m['docs_retrieved']}\n"
            f"Latency (sec): {m['latency_sec']}\n"
            f"{'-'*40}"
        )
