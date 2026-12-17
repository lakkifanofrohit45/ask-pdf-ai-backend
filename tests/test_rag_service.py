import unittest
from unittest.mock import patch

from app.services.rag_service import answer_question


class AnswerQuestionTests(unittest.TestCase):
    @patch("app.services.rag_service.generate_answer")
    @patch("app.services.rag_service.search_similar_chunks", return_value=[])
    def test_returns_fallback_without_calling_llm(self, search, generate):
        result = answer_question("question")

        self.assertEqual(
            result,
            {
                "answer": "No relevant information was found in the uploaded documents.",
                "sources": [],
            },
        )
        generate.assert_not_called()
        search.assert_called_once_with(question="question", top_k=3)

    @patch("app.services.rag_service.generate_answer", return_value="Grounded answer")
    @patch(
        "app.services.rag_service.search_similar_chunks",
        return_value=[
            {
                "content": "Relevant passage",
                "metadata": {
                    "filename": "guide.pdf",
                    "page_number": 4,
                    "chunk_number": 2,
                },
            },
            {
                "content": "Relevant passage",
                "metadata": {
                    "filename": "guide.pdf",
                    "page_number": 4,
                    "chunk_number": 2,
                },
            },
        ],
    )
    def test_builds_context_and_deduplicates_sources(self, search, generate):
        result = answer_question("question", top_k=2)

        self.assertEqual(result["answer"], "Grounded answer")
        self.assertEqual(
            result["sources"],
            [{
                "filename": "guide.pdf",
                "page_number": 4,
                "chunk_number": 2,
            }],
        )
        generate.assert_called_once()
        self.assertIn("Document: guide.pdf", generate.call_args.kwargs["context"])
        self.assertIn("Relevant passage", generate.call_args.kwargs["context"])
        search.assert_called_once_with(question="question", top_k=2)

    @patch("app.services.rag_service.generate_answer")
    @patch(
        "app.services.rag_service.search_similar_chunks",
        return_value=[{"content": "  ", "metadata": {}}],
    )
    def test_skips_llm_when_retrieved_chunks_have_no_content(self, search, generate):
        result = answer_question("question")

        self.assertEqual(
            result,
            {
                "answer": "No usable content was found in the retrieved documents.",
                "sources": [],
            },
        )
        generate.assert_not_called()
        search.assert_called_once()


if __name__ == "__main__":
    unittest.main()
