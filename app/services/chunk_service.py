
from langchain_text_splitters import RecursiveCharacterTextSplitter


def split_text_into_chunks(
    text: str,
    chunk_size: int = 1000,
    overlap: int = 150,
) -> list[str]:
    """Split text into fixed-size windows with a configurable overlap."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be non-negative and smaller than chunk_size")

    if not text:
        return []

    step = chunk_size - overlap
    return [
        text[start:start + chunk_size]
        for start in range(0, len(text), step)
    ]


class ChunkService:

    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 150
    ):
        if chunk_size <= 0:
            raise ValueError("chunk_size must be greater than zero")

        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError(
                "chunk_overlap must be non-negative and smaller than chunk_size"
            )

        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,

            # Split in this order:
            # 1. Paragraphs
            # 2. Lines
            # 3. Sentences
            # 4. Words
            # 5. Individual characters
            separators=[
                "\n\n",
                "\n",
                ". ",
                "? ",
                "! ",
                "; ",
                ", ",
                " ",
                ""
            ],

            length_function=len,
            keep_separator=True,
            strip_whitespace=True,
            add_start_index=True
        )

    def split_text(self, text: str) -> list[str]:
        """
        Split extracted PDF text into meaningful overlapping chunks.
        """

        if not text or not text.strip():
            return []

        chunks = self.text_splitter.split_text(text)

        return [
            chunk
            for chunk in chunks
            if chunk.strip()
        ]

    def split_documents(self, documents):
        """
        Split LangChain Document objects while preserving metadata.
        """

        return self.text_splitter.split_documents(documents)


def create_document_chunks(extracted_pages: list[dict]) -> list[dict]:
    """Split extracted PDF pages while retaining page and chunk numbering."""
    chunk_service = ChunkService()
    document_chunks = []

    for page in extracted_pages:
        if not isinstance(page, dict):
            raise ValueError("Every extracted page must be a mapping.")

        page_number = page.get("page_number")
        content = page.get("content")
        if page_number is None:
            raise ValueError("Every extracted page must contain a page number.")
        if not isinstance(content, str):
            raise ValueError("Every extracted page must contain text content.")

        for chunk_number, chunk in enumerate(
            chunk_service.split_text(content),
            start=1,
        ):
            document_chunks.append({
                "page_number": int(page_number),
                "chunk_number": chunk_number,
                "content": chunk,
            })

    if not document_chunks:
        raise ValueError("PDF contains no extractable text")

    return document_chunks
