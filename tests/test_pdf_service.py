import unittest
from types import SimpleNamespace
from unittest.mock import patch

from app.services.pdf_service import extract_pdf_text


class ExtractPdfTextTests(unittest.TestCase):
    @patch("app.services.pdf_service.PdfReader")
    def test_extracts_nonempty_pages_and_normalizes_whitespace(self, pdf_reader):
        pdf_reader.return_value = SimpleNamespace(
            is_encrypted=False,
            pages=[
                SimpleNamespace(extract_text=lambda: "  First line \r\n second line  "),
                SimpleNamespace(extract_text=lambda: " \n "),
                SimpleNamespace(extract_text=lambda: "Third page"),
            ],
        )

        pages = extract_pdf_text(b"%PDF-test")

        self.assertEqual(
            pages,
            [
                {"page_number": 1, "content": "First line\nsecond line"},
                {"page_number": 3, "content": "Third page"},
            ],
        )

    def test_rejects_empty_file_without_opening_reader(self):
        with patch("app.services.pdf_service.PdfReader") as pdf_reader:
            with self.assertRaisesRegex(ValueError, "file is empty"):
                extract_pdf_text(b"")

        pdf_reader.assert_not_called()

    @patch("app.services.pdf_service.PdfReader")
    def test_rejects_encrypted_pdf(self, pdf_reader):
        pdf_reader.return_value = SimpleNamespace(is_encrypted=True)

        with self.assertRaisesRegex(ValueError, "Encrypted PDFs"):
            extract_pdf_text(b"%PDF-encrypted")

    @patch("app.services.pdf_service.PdfReader")
    def test_rejects_pdf_without_extractable_text(self, pdf_reader):
        pdf_reader.return_value = SimpleNamespace(
            is_encrypted=False,
            pages=[SimpleNamespace(extract_text=lambda: None)],
        )

        with self.assertRaisesRegex(ValueError, "No extractable text"):
            extract_pdf_text(b"%PDF-image-only")


if __name__ == "__main__":
    unittest.main()
