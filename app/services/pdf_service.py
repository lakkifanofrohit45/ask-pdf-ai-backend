
from io import BytesIO

from pypdf import PdfReader


def extract_pdf_text(file_bytes: bytes) -> list[dict]:
    """
    Extract text from a PDF while preserving page numbers.
    """

    if not file_bytes:
        raise ValueError("Uploaded PDF file is empty.")

    pdf_reader = PdfReader(BytesIO(file_bytes))

    if pdf_reader.is_encrypted:
        raise ValueError("Encrypted PDFs are not supported.")

    extracted_pages = []

    for page_number, page in enumerate(pdf_reader.pages, start=1):

        text = page.extract_text() or ""

        # Normalize whitespace without removing paragraph boundaries
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        text = "\n".join(
            line.strip()
            for line in text.splitlines()
        )

        text = text.strip()

        # Skip pages without extractable text
        if not text:
            continue

        extracted_pages.append({
            "page_number": page_number,
            "content": text
        })

    if not extracted_pages:
        raise ValueError(
            "No extractable text found in the PDF. "
            "The document may contain scanned images."
        )

    return extracted_pages
