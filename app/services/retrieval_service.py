
from app.services.embedding_service import get_embedding_model
from app.services.vector_store_service import get_chroma_collection


def search_similar_chunks(
    question: str,
    top_k: int = 3,
    filename: str | None = None
) -> list[dict]:

    # Step 1: Validate input
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question must not be empty.")

    if top_k < 1:
        raise ValueError("top_k must be greater than zero.")

    # Step 2: Get ChromaDB collection
    collection = get_chroma_collection()

    collection_size = collection.count()

    if collection_size == 0:
        return []

    # Step 3: Load the same embedding model used during ingestion
    embedding_model = get_embedding_model()

    # Step 4: Convert question into embedding vector
    question_embedding = embedding_model.embed_query(
        question.strip()
    )

    # Step 5: Prepare optional document filter
    query_filter = None

    if filename:
        query_filter = {
            "filename": filename
        }

    # Step 6: Retrieve relevant chunks
    query_options = {
        "query_embeddings": [question_embedding],
        "n_results": min(top_k, collection_size),
        "include": [
            "documents",
            "metadatas",
            "distances"
        ],
    }

    if query_filter is not None:
        query_options["where"] = query_filter

    results = collection.query(**query_options)

    # Step 7: Handle empty results
    if not results or not results.get("ids") or not results["ids"][0]:
        return []

    matching_chunks = []

    # Step 8: Convert ChromaDB response into application format
    for index, chunk_id in enumerate(results["ids"][0]):

        document = results["documents"][0][index]
        metadata = results["metadatas"][0][index]
        distance = results["distances"][0][index]

        if not document or not metadata:
            continue

        matching_chunks.append({
            "chunk_id": chunk_id,
            "content": document,
            "metadata": metadata,
            "distance": distance
        })

    return matching_chunks
