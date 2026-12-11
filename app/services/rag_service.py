
from app.services.retrieval_service import search_similar_chunks
from app.services.llm_service import generate_answer


def answer_question(
    question: str,
    top_k: int = 3
) -> dict:

    # Step 1: Retrieve relevant chunks from ChromaDB
    matching_chunks = search_similar_chunks(
        question=question,
        top_k=top_k
    )

    # Step 2: Handle empty retrieval results
    if not matching_chunks:
        return {
            "answer": "No relevant information was found in the uploaded documents.",
            "sources": []
        }

    # Step 3: Build context and collect source metadata
    context_parts = []
    sources = []
    seen_sources = set()

    for chunk in matching_chunks:

        content = chunk.get("content", "")
        metadata = chunk.get("metadata", {})

        if not content.strip():
            continue

        filename = metadata.get("filename", "Unknown document")
        page_number = metadata.get("page_number")
        chunk_number = metadata.get("chunk_number")

        # Prepare context for Gemini
        context_parts.append(
            f"""
Document: {filename}
Page: {page_number if page_number is not None else "Unknown"}

Content:
{content}
"""
        )

        # Avoid duplicate source references
        source_key = (filename, page_number, chunk_number)

        if source_key not in seen_sources:

            sources.append({
                "filename": filename,
                "page_number": page_number,
                "chunk_number": chunk_number
            })

            seen_sources.add(source_key)

    # Step 4: Handle chunks without usable content
    if not context_parts:
        return {
            "answer": "No usable content was found in the retrieved documents.",
            "sources": []
        }

    context = "\n\n---\n\n".join(context_parts)

    # Step 5: Generate answer using Gemini
    answer = generate_answer(
        question=question,
        context=context
    )

    # Step 6: Return answer and source references
    return {
        "answer": answer,
        "sources": sources
    }
