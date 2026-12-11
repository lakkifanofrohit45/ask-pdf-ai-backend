
import logging

from fastapi import APIRouter, UploadFile, File, HTTPException
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field
from pypdf.errors import PdfReadError

from app.services.pdf_service import extract_pdf_text
from app.services.chunk_service import create_document_chunks
from app.services.embedding_service import generate_embeddings
from app.services.vector_store_service import store_embedded_chunks
from app.services.retrieval_service import search_similar_chunks
from app.services.rag_service import answer_question


logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/api/v1/documents",
    tags=["Documents"]
)

MAX_UPLOAD_BYTES = 10 * 1024 * 1024


# =========================
# Request DTOs
# =========================

class SearchRequest(BaseModel):

    question: str = Field(
        min_length=3,
        description="Question to search in uploaded PDF documents"
    )

    top_k: int = Field(
        default=3,
        ge=1,
        le=10
    )


class AskRequest(BaseModel):

    question: str = Field(
        min_length=3,
        description="Question to ask uploaded PDF documents"
    )

    top_k: int = Field(
        default=3,
        ge=1,
        le=10
    )


# =========================
# PDF Processing Pipeline
# =========================

def process_pdf(
    file_bytes: bytes,
    filename: str
) -> dict:

    # Step 1: Extract PDF text page by page
    extracted_pages = extract_pdf_text(file_bytes)

    # Step 2: Recursive text splitting
    document_chunks = create_document_chunks(extracted_pages)

    if not document_chunks:
        raise ValueError("No text chunks generated from PDF.")

    # Step 3: Generate embeddings
    embedded_chunks = generate_embeddings(document_chunks)

    # Step 4: Store vectors in ChromaDB
    stored_ids = store_embedded_chunks(
        embedded_chunks=embedded_chunks,
        filename=filename
    )

    return {
        "filename": filename,
        "total_pages": len(extracted_pages),
        "total_chunks": len(document_chunks),
        "total_embedded_chunks": len(embedded_chunks),
        "total_stored_chunks": len(stored_ids),
        "embedding_dimensions": (
            len(embedded_chunks[0]["embedding"])
            if embedded_chunks else 0
        )
    }


# =========================
# PDF Upload API
# =========================

@router.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):

    try:

        filename = file.filename

        if not filename or not filename.lower().endswith(".pdf"):
            raise HTTPException(
                status_code=400,
                detail="Only PDF files are allowed."
            )

        # Prevent path components from being used as filename
        filename = filename.replace("\\", "/").split("/")[-1]

        # Read bounded upload content
        file_bytes = await file.read(MAX_UPLOAD_BYTES + 1)

        if len(file_bytes) > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail="PDF file size must not exceed 10 MB."
            )

        # Validate PDF signature
        if not file_bytes.startswith(b"%PDF-"):
            raise HTTPException(
                status_code=400,
                detail="Invalid PDF file."
            )

        # Run synchronous processing outside the async event loop
        result = await run_in_threadpool(
            process_pdf,
            file_bytes,
            filename
        )

        logger.info(
            "PDF processed successfully: %s",
            filename
        )

        return result

    except HTTPException:
        raise

    except (PdfReadError, ValueError) as exc:

        logger.warning(
            "PDF processing validation failed: %s",
            exc
        )

        raise HTTPException(
            status_code=422,
            detail=str(exc)
        ) from exc

    except Exception as exc:

        logger.exception("PDF upload processing failed")

        raise HTTPException(
            status_code=500,
            detail="Unable to process PDF document."
        ) from exc

    finally:
        await file.close()


# =========================
# Semantic Search API
# =========================

@router.post("/search")
def search_documents(request: SearchRequest):

    try:

        matching_chunks = search_similar_chunks(
            question=request.question,
            top_k=request.top_k
        )

        return {
            "question": request.question,
            "total_results": len(matching_chunks),
            "results": matching_chunks
        }

    except ValueError as exc:

        raise HTTPException(
            status_code=400,
            detail=str(exc)
        ) from exc

    except Exception as exc:

        logger.exception("Document search failed")

        raise HTTPException(
            status_code=500,
            detail="Unable to search PDF documents."
        ) from exc


# =========================
# RAG Question Answer API
# =========================

@router.post("/ask")
def ask_document(request: AskRequest):

    try:

        result = answer_question(
            question=request.question,
            top_k=request.top_k
        )

        return {
            "question": request.question,
            "answer": result["answer"],
            "sources": result["sources"]
        }

    except ValueError as exc:

        raise HTTPException(
            status_code=400,
            detail=str(exc)
        ) from exc

    except Exception as exc:

        logger.exception("PDF question answering failed")

        raise HTTPException(
            status_code=502,
            detail="Unable to generate an answer. Check application logs."
        ) from exc
