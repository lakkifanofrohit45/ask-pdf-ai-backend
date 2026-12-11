# Ask PDF AI — Technical Flow

## 1. Start-up and configuration

1. Uvicorn imports `app.main:app`.
2. `app.main` creates the FastAPI app, installs CORS middleware for the two
   configured local frontend origins, and registers the document router.
3. The first vector-store operation initializes (and caches) a persistent
   ChromaDB client and the `pdf_documents` collection under
   `vectorstore/chroma_db`.
4. The first embedding operation loads (and caches) the CPU
   `sentence-transformers/all-MiniLM-L6-v2` model.
5. The Gemini API client is initialized lazily on the first answer request;
   it requires `GEMINI_API_KEY`. `GEMINI_MODEL` may override the default model.

Run locally from the project directory:

```powershell
python -m pip install -r requirements.txt
python -m uvicorn app.main:app --reload
```

## 2. PDF upload and indexing

Request: `POST /api/v1/documents/upload`, multipart form field `file`.

```text
UploadFile
  -> validate filename extension
  -> read at most 10 MiB + 1 byte
  -> reject oversize content (413)
  -> validate %PDF- signature (400)
  -> run process_pdf in a worker thread
       -> extract_pdf_text(bytes)
            -> reject empty/encrypted PDFs
            -> extract each page with pypdf
            -> normalize line endings and whitespace
            -> retain {page_number, content} for non-empty pages
       -> create_document_chunks(pages)
            -> split each page with RecursiveCharacterTextSplitter
            -> retain page_number, per-page chunk_number, and content
            -> reject PDFs with no extractable text
       -> generate_embeddings(chunks)
            -> validate chunk text
            -> embed texts as a batch
            -> verify count and 384-dimensional vectors
       -> store_embedded_chunks(chunks, filename)
            -> validate required metadata and vector presence
            -> create UUID per chunk
            -> add documents, vectors, and metadata to Chroma
  -> return file and processing counts
```

The upload response contains `filename`, `total_pages`, `total_chunks`,
`total_embedded_chunks`, `total_stored_chunks`, and `embedding_dimensions`.
Validation failures raised by PDF processing become HTTP 422 responses.
Unexpected processing failures are logged and returned as HTTP 500.

## 3. Semantic search

Request: `POST /api/v1/documents/search`.

```text
validate question and top_k with Pydantic
  -> search_similar_chunks(question, top_k)
       -> reject blank question / non-positive top_k
       -> count vectors; return [] when collection is empty
       -> embed question with the same cached embedding model
       -> Chroma query, n_results = min(top_k, collection count)
       -> map IDs, text, metadata, and distance to result records
  -> return question, total_results, and results
```

Each search result contains `chunk_id`, `content`, `metadata`, and `distance`.
The current public search route does not expose a filename filter, although the
retrieval service supports one internally.

## 4. Question answering (RAG)

Request: `POST /api/v1/documents/ask`.

```text
validate question and top_k with Pydantic
  -> answer_question(question, top_k)
       -> retrieve matching chunks using semantic search
       -> if none: return a fixed no-relevant-information answer and no sources
       -> build context from chunk text and document/page metadata
       -> deduplicate source references by filename/page/chunk
       -> generate_answer(question, context)
            -> validate non-empty inputs
            -> initialize Gemini client from GEMINI_API_KEY
            -> send system instructions and context/question to Gemini
            -> require non-empty response text
       -> return answer and sources
  -> return question, answer, and sources
```

The Gemini instructions direct the model to answer only from supplied context,
handle conflicting information explicitly, and treat PDF text as untrusted
content rather than instructions. This is a grounding measure, not a guarantee
that model output is always correct; callers should present citations and allow
users to verify source pages.

## 5. Error handling and status codes

| Condition | Response behavior |
| --- | --- |
| Missing/non-PDF filename or invalid PDF signature | HTTP 400 |
| Upload exceeds the configured 10 MiB limit | HTTP 413 |
| PDF cannot be processed or has no extractable text | HTTP 422 |
| Request model validation fails | FastAPI HTTP 422 |
| Search/ask service raises `ValueError` | HTTP 400 |
| Unexpected search failure | Logged, then HTTP 500 |
| Unexpected Gemini/RAG failure | Logged, then HTTP 502 |

## 6. Data and lifecycle

The Chroma collection is persisted locally and is not cleared on restart.
Every upload creates new chunk UUIDs; repeated uploads accumulate additional
records, even when filenames match. There is currently no API for listing or
deleting a document's vectors, no OCR path for image-only PDFs, and no
per-document access-control layer. `GET /health/ready` is presently a static
response rather than a dependency probe.

## 7. Tests

Run the project tests from the project root:

```powershell
python -m pytest tests -q
```

Current test modules cover chunk splitting and metadata, embedding result
validation, retrieval behavior, and upload validation. External Gemini calls
and persistent vector-store behavior should be mocked in unit/API tests so
tests remain deterministic and do not require API credentials.
