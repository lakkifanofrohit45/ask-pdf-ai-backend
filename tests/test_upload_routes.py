import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.main import app


class UploadRouteTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    @patch("app.api.routes.MAX_UPLOAD_BYTES", 10)
    @patch("app.api.routes.extract_pdf_text")
    def test_rejects_oversized_pdf_before_processing(self, extract_pdf_text):
        response = self.client.post(
            "/api/v1/documents/upload",
            files={"file": ("large.pdf", b"%PDF-" + b"x" * 6, "application/pdf")},
        )

        self.assertEqual(response.status_code, 413)
        extract_pdf_text.assert_not_called()

    @patch(
        "app.api.routes.extract_pdf_text",
        return_value=[{"page_number": 1, "content": " \n"}],
    )
    def test_rejects_pdf_without_extractable_text(self, extract_pdf_text):
        response = self.client.post(
            "/api/v1/documents/upload",
            files={"file": ("blank.pdf", b"%PDF-test", "application/pdf")},
        )

        self.assertEqual(response.status_code, 422)
        self.assertEqual(response.json()["detail"], "PDF contains no extractable text")


if __name__ == "__main__":
    unittest.main()
