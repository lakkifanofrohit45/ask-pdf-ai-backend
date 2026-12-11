# Ask PDF AI — High-Level Architecture

## Purpose

Ask PDF AI is a backend service for uploading text-based PDF documents,
searching their contents semantically, and answering questions with retrieved
document passages. The answer-generation step uses Retrieval-Augmented
Generation (RAG): the language model receives retrieved PDF text as context
rather than relying only on its general knowledge.

## System context

```text
Client / web UI
      |
      | HTTP + JSON / multipart PDF
      v
FastAPI application (app.main)
      |
      +-- Document API (app.api.routes)
      |     +-- PDF extraction (pypdf)
      |     +-- Text chunking (LangChain text splitter)
      |     +-- Embeddings (Hugging Face sentence-transformers)
      |     +-- Vector persistence and search (ChromaDB)
      |     +-- Answer generation (Google Gemini API)
      |
      +-- Health endpoints
```

The application currently runs as one Python process. ChromaDB is a local,
persistent store under `vectorstore/chroma_db`; the embedding model is loaded
locally and cached in process; Gemini is an external API dependency used only
when generating answers. The client is external to this backend repository;
CORS currently permits the local development origins configured in
`app/main.py`.

## Code responsibilities

| Area | Responsibility |
| --- | --- |
| `app/main.py` | Creates the FastAPI application, configures CORS, and registers API and health routes. |
| `app/api/routes.py` | Validates requests, handles uploads, invokes services, and maps errors to HTTP responses. |
| `app/services/pdf_service.py` | Extracts non-empty text from PDF pages and retains page numbers. |
| `app/services/chunk_service.py` | Splits page text into overlapping chunks and attaches page/chunk metadata. |
| `app/services/embedding_service.py` | Loads the configured sentence-transformers model and embeds document text. |
| `app/services/vector_store_service.py` | Creates the persistent Chroma collection and stores embedded chunks. |
| `app/services/retrieval_service.py` | Embeds a question and retrieves the nearest stored chunks. |
| `app/services/rag_service.py` | Builds grounded context and source references for answer generation. |
| `app/services/llm_service.py` | Calls Gemini and rejects empty model responses. |
| `tests/` | Unit and API tests for chunking, embedding validation, retrieval, and uploads. |
| `data/documents/` | Intended location for document-related local data; uploads are currently indexed in Chroma rather than copied here. |
| `vectorstore/chroma_db/` | Runtime persistence location for the Chroma vector collection; database files are git-ignored. |

## Main runtime dependencies

- FastAPI and Uvicorn provide the HTTP API and ASGI server.
- pypdf extracts text from PDFs; scanned/image-only PDFs require OCR, which is
  not currently implemented.
- `sentence-transformers/all-MiniLM-L6-v2` generates 384-dimensional,
  normalized vectors locally.
- ChromaDB persists vectors, chunk text, and filename/page/chunk metadata.
- Google Gemini generates answers from retrieved context. A
  `GEMINI_API_KEY` must be available to answer requests.

## External API

All document operations use the `/api/v1/documents` prefix:

| Method and path | Purpose |
| --- | --- |
| `POST /api/v1/documents/upload` | Accepts a PDF multipart field named `file` (maximum 10 MiB), processes it, and returns page/chunk/storage counts. |
| `POST /api/v1/documents/search` | Accepts `{ "question": "...", "top_k": 3 }` and returns matching chunks with distance and metadata. |
| `POST /api/v1/documents/ask` | Accepts `{ "question": "...", "top_k": 3 }` and returns an answer and source references. |
| `GET /` | Returns a welcome message and application version. |
| `GET /health` | Returns a basic process health response. |
| `GET /health/ready` | Currently returns a static readiness response; it does not probe model or external API availability. |

Questions must contain at least three characters. `top_k` defaults to 3 and is
bounded from 1 to 10. Interactive OpenAPI documentation is available at
`/docs` and `/redoc`.

## Persistence and identity

Stored chunks have generated UUID identifiers. Each record stores the chunk
text, its embedding, and metadata containing `filename`, `page_number`, and
`chunk_number`. The current API has no document list/delete operation and does
not attach a stable upload/document ID to chunks; uploads with the same
filename are therefore not distinguished as separate documents in metadata.

## Operational boundaries

- The upload route limits the amount read from each upload and runs synchronous
  PDF/model/vector operations in a thread pool.
- Search and ask endpoints are synchronous FastAPI handlers and run outside
  the event loop.
- The embedding model and Gemini client are cached within the application
  process. Each worker/process has its own in-memory cache.
- ChromaDB is local filesystem persistence. A multi-instance deployment needs
  shared/managed vector storage or a deployment strategy that routes requests
  consistently to the same store.
- API keys belong in local environment configuration, not in source control.
