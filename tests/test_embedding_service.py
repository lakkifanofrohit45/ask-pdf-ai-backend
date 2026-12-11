import unittest
from unittest.mock import patch

from app.services.embedding_service import generate_embeddings


class GenerateEmbeddingsTests(unittest.TestCase):
    @patch("app.services.embedding_service.get_embedding_model")
    def test_raises_if_embedding_count_does_not_match_chunks(
        self, get_embedding_model
    ):
        embedding_model = get_embedding_model.return_value
        embedding_model.embed_documents.return_value = []

        with self.assertRaisesRegex(RuntimeError, "different number of vectors"):
            generate_embeddings([{"content": "text"}])


if __name__ == "__main__":
    unittest.main()
