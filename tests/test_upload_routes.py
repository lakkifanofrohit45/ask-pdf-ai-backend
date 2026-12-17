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

    @patch("app.api.routes.process_pdf", return_value={"total_chunks": 1})
    def test_upload_sanitizes_filename_and_returns_processing_result(self, process_pdf):
        response = self.client.post(
            "/api/v1/documents/upload",
            files={"file": ("../report.pdf", b"%PDF-test", "application/pdf")},
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"total_chunks": 1})
        process_pdf.assert_called_once_with(b"%PDF-test", "report.pdf")

    @patch("app.api.routes.process_pdf")
    def test_rejects_non_pdf_extension_before_processing(self, process_pdf):
        response = self.client.post(
            "/api/v1/documents/upload",
            files={"file": ("report.txt", b"%PDF-test", "application/pdf")},
        )

        self.assertEqual(response.status_code, 400)
        process_pdf.assert_not_called()

    @patch("app.api.routes.process_pdf")
    def test_rejects_invalid_pdf_signature_before_processing(self, process_pdf):
        response = self.client.post(
            "/api/v1/documents/upload",
            files={"file": ("report.pdf", b"not a PDF", "application/pdf")},
        )

        self.assertEqual(response.status_code, 400)
        process_pdf.assert_not_called()

    @patch(
        "app.api.routes.search_similar_chunks",
        return_value=[{"chunk_id": "chunk-1", "content": "Relevant text"}],
    )
    def test_search_returns_matching_chunks(self, search):
        response = self.client.post(
            "/api/v1/documents/search",
            json={"question": "What is relevant?"},
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["total_results"], 1)
        self.assertEqual(response.json()["results"][0]["chunk_id"], "chunk-1")
        search.assert_called_once_with(question="What is relevant?", top_k=3)

    @patch("app.api.routes.search_similar_chunks")
    def test_search_rejects_invalid_request_without_calling_service(self, search):
        for payload in (
            {"question": "ok"},
            {"question": "Valid question", "top_k": 11},
        ):
            with self.subTest(payload=payload):
                response = self.client.post(
                    "/api/v1/documents/search",
                    json=payload,
                )
                self.assertEqual(response.status_code, 422)

        search.assert_not_called()

    @patch(
        "app.api.routes.answer_question",
        return_value={"answer": "Grounded answer", "sources": []},
    )
    def test_ask_returns_answer_and_sources(self, answer_question):
        response = self.client.post(
            "/api/v1/documents/ask",
            json={"question": "What does this document say?", "top_k": 5},
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["answer"], "Grounded answer")
        self.assertEqual(response.json()["sources"], [])
        answer_question.assert_called_once_with(
            question="What does this document say?",
            top_k=5,
        )

    @patch(
        "app.api.routes.answer_question",
        side_effect=RuntimeError("provider unavailable"),
    )
    def test_ask_returns_gateway_error_for_generation_failure(self, answer_question):
        response = self.client.post(
            "/api/v1/documents/ask",
            json={"question": "What does this document say?"},
        )

        self.assertEqual(response.status_code, 502)
        self.assertEqual(
            response.json()["detail"],
            "Unable to generate an answer. Check application logs.",
        )
        answer_question.assert_called_once()


if __name__ == "__main__":
    unittest.main()
