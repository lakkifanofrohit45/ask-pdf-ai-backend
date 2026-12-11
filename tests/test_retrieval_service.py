import unittest
from unittest.mock import Mock, patch

from app.services.retrieval_service import search_similar_chunks


class SearchSimilarChunksTests(unittest.TestCase):
    @patch("app.services.retrieval_service.get_embedding_model")
    @patch("app.services.retrieval_service.get_chroma_collection")
    def test_empty_collection_skips_embedding_model(
        self, get_collection, get_embedding_model
    ):
        collection = Mock()
        collection.count.return_value = 0
        get_collection.return_value = collection

        self.assertEqual(search_similar_chunks("question"), [])
        get_embedding_model.assert_not_called()
        collection.query.assert_not_called()

    def test_rejects_blank_question(self):
        with self.assertRaises(ValueError):
            search_similar_chunks("   ")

    def test_rejects_non_positive_top_k(self):
        with self.assertRaises(ValueError):
            search_similar_chunks("question", top_k=0)

    @patch("app.services.retrieval_service.get_embedding_model")
    @patch("app.services.retrieval_service.get_chroma_collection")
    def test_limits_query_to_available_chunks(
        self, get_collection, get_embedding_model
    ):
        collection = Mock()
        collection.count.return_value = 1
        collection.query.return_value = {
            "ids": [["chunk-1"]],
            "documents": [["relevant text"]],
            "metadatas": [[{"filename": "doc.pdf"}]],
            "distances": [[0.1]],
        }
        get_collection.return_value = collection
        embedding_model = Mock()
        embedding_model.embed_query.return_value = [0.2]
        get_embedding_model.return_value = embedding_model

        results = search_similar_chunks("question", top_k=3)

        self.assertEqual(len(results), 1)
        collection.query.assert_called_once_with(
            query_embeddings=[[0.2]],
            n_results=1,
            include=["documents", "metadatas", "distances"],
        )


if __name__ == "__main__":
    unittest.main()
