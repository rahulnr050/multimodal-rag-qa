from ingest import extract_text_tables_images_and_charts
from vector_store import create_vector_store
from qa import answer_question
from evaluation import evaluate_retrieval, print_metrics
from summarizer import summarize_documents


def main():
    print("\nIngesting document...")

    # -----------------------------------
    # STEP 1: Ingest multi-modal content
    # -----------------------------------
    documents = extract_text_tables_images_and_charts()
    print(f"Total documents ingested: {len(documents)}")

    # -----------------------------------
    # STEP 2: Create vector database
    # -----------------------------------
    db = create_vector_store(documents)
    print("Vector database created successfully.")

    # -----------------------------------
    # BONUS 4: Retrieval Evaluation (CLI)
    # -----------------------------------
    test_queries = [
        "What is the purpose of this document?",
        "Summarize the key topics discussed",
        "Are there any tables with numerical data?",
        "Which section discusses compliance or regulations?"
    ]

    metrics = evaluate_retrieval(db, test_queries)
    print_metrics(metrics)

    # -----------------------------------
    # STEP 3: Interactive QA Loop
    # -----------------------------------
    while True:
        print("\nAsk a question (or type 'exit'):")
        query = input("> ").strip()

        if query.lower() == "exit":
            print("Exiting QA system.")
            break

        # -----------------------------------
        # BONUS 1 + 2 + 3:
        # Hybrid Retrieval + Reranking + QA
        # -----------------------------------
        answer, retrieved_docs = answer_question(
            query=query,
            db=db,
            return_docs=True
        )

        print("\n--- Answer ---")
        print(answer)

        # -----------------------------------
        # BONUS 3: Source Attribution
        # -----------------------------------
        print("\n--- Sources ---")
        for i, doc in enumerate(retrieved_docs, 1):
            page = doc.metadata.get("page", "N/A")
            dtype = doc.metadata.get("type", "text")
            print(f"[{i}] Page {page} | Type: {dtype}")

        # -----------------------------------
        # BONUS 3: Summarization / Briefing
        # -----------------------------------
        print("\n--- Context Summary ---")
        summary = summarize_documents(retrieved_docs)
        print(summary)


if __name__ == "__main__":
    main()
