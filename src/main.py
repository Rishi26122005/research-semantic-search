import os

from pdf_loader import load_all_pdfs
from chunker import chunk_text
from embeddings import EmbeddingsModel
from vector_store import FAISSVectorStore
from retriever import PaperRetriever


PAPERS_FOLDER = "data/papers"

VECTOR_FOLDER = "vector_store"


def build_database():

    print("\n========== BUILDING DATABASE ==========\n")

    # Step 1: Extract PDF text
    documents = load_all_pdfs(PAPERS_FOLDER)

    if not documents:
        print("No readable PDF documents found!")
        return

    print(f"\nExtracted pages: {len(documents)}")

    # Step 2: Chunk documents
    chunks = chunk_text(
        documents,
        chunk_size=500,
        overlap=100
    )

    print(f"Total chunks created: {len(chunks)}")

    if not chunks:
        print("No text chunks generated!")
        return

    # Step 3: Generate embeddings
    embedding_model = EmbeddingsModel()

    texts = [
        chunk["text"] for chunk in chunks
    ]

    embeddings = embedding_model.generate_embeddings(texts)

    # Step 4: Store in FAISS
    vector_store = FAISSVectorStore(
        dimension=384,
        store_path=VECTOR_FOLDER
    )

    vector_store.add_embeddings(
        embeddings,
        chunks
    )

    vector_store.save()

    print("\nDatabase built successfully!")


def search_papers():

    print("\n========== RESEARCH PAPER SEARCH ==========\n")

    # Step 1: Load embedding model
    embedding_model = EmbeddingsModel()

    # Step 2: Load FAISS database
    vector_store = FAISSVectorStore(
        dimension=384,
        store_path=VECTOR_FOLDER
    )

    loaded = vector_store.load()

    if not loaded:

        print("Database not found. Build the database first.")

        return

    # Step 3: Initialize retriever
    retriever = PaperRetriever(
        embedding_model,
        vector_store
    )

    # Step 4: User query
    query = input("\nEnter your research question: ")

    if not query.strip():
        print("Please enter a valid question.")
        return

    # Step 5: Retrieve top 5 results
    results = retriever.search(
        query,
        top_k=5
    )

    # Step 6: Display results
    print("\n========== TOP 5 RESULTS ==========\n")

    if not results:
        print("No matching research papers found.")
        return

    for i, result in enumerate(results, start=1):

        metadata = result["metadata"]

        print(f"\nResult {i}")

        print("-" * 60)

        print(f"Paper Title: {metadata['paper_title']}")

        print(f"File: {metadata['filename']}")

        print(f"Page: {metadata['page_number']}")

        print(f"Similarity Score: {result['score']:.4f}")

        print("\nRelevant Text:")

        print(metadata["text"][:700])

        print("-" * 60)


def main():

    while True:

        print("\n===================================")

        print(" RESEARCH PAPER SEMANTIC SEARCH")

        print("===================================")

        print("1. Build / Update Database")

        print("2. Search Research Papers")

        print("3. Exit")

        choice = input("\nEnter your choice: ")

        if choice == "1":

            build_database()

        elif choice == "2":

            search_papers()

        elif choice == "3":

            print("Exiting application...")

            break

        else:

            print("Invalid choice. Try again!")


if __name__ == "__main__":

    main()
