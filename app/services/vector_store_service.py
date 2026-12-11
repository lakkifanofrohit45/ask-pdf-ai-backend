
from pathlib import Path
from functools import lru_cache
from uuid import uuid4

import chromadb


COLLECTION_NAME = "pdf_documents"


@lru_cache(maxsize=1)
def get_chroma_collection():

    # Find project root
    project_root = Path(__file__).resolve().parents[2]

    # Persistent ChromaDB directory
    database_path = project_root / "vectorstore" / "chroma_db"

    database_path.mkdir(parents=True, exist_ok=True)

    # Create persistent ChromaDB client
    client = chromadb.PersistentClient(
        path=str(database_path)
    )

    # Get or create collection
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
        embedding_function=None
    )

    return collection


def store_embedded_chunks(
    embedded_chunks: list[dict],
    filename: str
) -> list[str]:

    if not embedded_chunks:
        return []

    collection = get_chroma_collection()

    ids = []
    documents = []
    embeddings = []
    metadatas = []

    for chunk in embedded_chunks:

        content = chunk.get("content")
        embedding = chunk.get("embedding")

        if not content or embedding is None:
            raise ValueError(
                "Every chunk must contain content and embedding."
            )

        page_number = chunk.get("page_number")
        chunk_number = chunk.get("chunk_number")

        if page_number is None or chunk_number is None:
            raise ValueError(
                "Every chunk must contain page_number and chunk_number."
            )

        if len(embedding) == 0:
            raise ValueError("Embedding cannot be empty.")

        ids.append(str(uuid4()))

        documents.append(content)

        embeddings.append(embedding)

        metadatas.append({
            "filename": filename,
            "page_number": int(page_number),
            "chunk_number": int(chunk_number)
        })

    # Insert all chunks in one batch
    collection.add(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas
    )

    return ids


def get_collection_count() -> int:

    collection = get_chroma_collection()

    return collection.count()
