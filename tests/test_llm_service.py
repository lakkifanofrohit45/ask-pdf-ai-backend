import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from app.services.llm_service import generate_answer


class GenerateAnswerTests(unittest.TestCase):
    def test_rejects_blank_question_before_client_initialization(self):
        with patch("app.services.llm_service.get_gemini_client") as get_client:
            with self.assertRaisesRegex(ValueError, "Question cannot be empty"):
                generate_answer("  ", "some context")

        get_client.assert_not_called()

    def test_rejects_blank_context_before_client_initialization(self):
        with patch("app.services.llm_service.get_gemini_client") as get_client:
            with self.assertRaisesRegex(ValueError, "Context cannot be empty"):
                generate_answer("question", "  ")

        get_client.assert_not_called()

    @patch("app.services.llm_service.get_gemini_client")
    def test_strips_answer_and_uses_configured_model(self, get_client):
        response = SimpleNamespace(text="  Grounded answer \n")
        client = Mock()
        client.models.generate_content.return_value = response
        get_client.return_value = client

        with patch("app.services.llm_service.MODEL_NAME", "test-model"):
            answer = generate_answer(" question ", " context ")

        self.assertEqual(answer, "Grounded answer")
        client.models.generate_content.assert_called_once()
        self.assertEqual(
            client.models.generate_content.call_args.kwargs["model"],
            "test-model",
        )

    @patch("app.services.llm_service.get_gemini_client")
    def test_rejects_whitespace_only_model_response(self, get_client):
        client = Mock()
        client.models.generate_content.return_value = SimpleNamespace(text="  \n")
        get_client.return_value = client

        with self.assertRaisesRegex(RuntimeError, "empty response"):
            generate_answer("question", "context")


if __name__ == "__main__":
    unittest.main()
