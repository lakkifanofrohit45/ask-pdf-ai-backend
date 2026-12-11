
from functools import lru_cache

from langchain_huggingface import HuggingFaceEmbeddings


EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIMENSION = 384


@lru_cache(maxsize=1)
def get_embedding_model():

    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL_NAME,
        model_kwargs={
            "device": "cpu"
        },
        encode_kwargs={
            "normalize_embeddings": True,
            "batch_size": 32
        }
    )


def generate_embeddings(
    document_chunks: list[dict]
) -> list[dict]:

    if not document_chunks:
        return []

    embedding_model = get_embedding_model()

    # Validate and extract chunk text
    texts = []

    for chunk in document_chunks:

        content = chunk.get("content")

        if not isinstance(content, str) or not content.strip():
            raise ValueError(
                "Every document chunk must contain valid text content."
            )

        texts.append(content)

    # Generate embeddings in batch
    vectors = embedding_model.embed_documents(texts)

    # Validate embedding count
    if len(vectors) != len(document_chunks):
        raise RuntimeError(
            "Embedding model returned a different number of vectors "
            "than the number of document chunks."
        )

    embedded_chunks = []

    # Preserve metadata and attach embedding vectors
    for chunk, vector in zip(document_chunks, vectors):

        if len(vector) != EMBEDDING_DIMENSION:
            raise RuntimeError(
                f"Expected {EMBEDDING_DIMENSION} dimensions, "
                f"but received {len(vector)}."
            )

        embedded_chunks.append({
            **chunk,
            "embedding": vector
        })

    return embedded_chunks
