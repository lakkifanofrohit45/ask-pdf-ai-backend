import unittest
from unittest.mock import Mock, patch

from app.services.vector_store_service import store_embedded_chunks


class StoreEmbeddedChunksTests(unittest.TestCase):
    @patch("app.services.vector_store_service.get_chroma_collection")
    def test_empty_input_does_not_initialize_collection(self, get_collection):
        self.assertEqual(store_embedded_chunks([], "guide.pdf"), [])
        get_collection.assert_not_called()

    @patch("app.services.vector_store_service.get_chroma_collection")
    def test_stores_text_embeddings_and_source_metadata(self, get_collection):
        collection = Mock()
        get_collection.return_value = collection
        chunks = [{
            "content": "Useful passage",
            "embedding": [0.1, 0.2],
            "page_number": 3,
            "chunk_number": 1,
        }]

        ids = store_embedded_chunks(chunks, "guide.pdf")

        self.assertEqual(len(ids), 1)
        collection.add.assert_called_once()
        call = collection.add.call_args.kwargs
        self.assertEqual(call["ids"], ids)
        self.assertEqual(call["documents"], ["Useful passage"])
        self.assertEqual(call["embeddings"], [[0.1, 0.2]])
        self.assertEqual(
            call["metadatas"],
            [{
                "filename": "guide.pdf",
                "page_number": 3,
                "chunk_number": 1,
            }],
        )

    @patch("app.services.vector_store_service.get_chroma_collection")
    def test_rejects_missing_chunk_metadata_before_storage(self, get_collection):
        collection = get_collection.return_value

        with self.assertRaisesRegex(ValueError, "page_number and chunk_number"):
            store_embedded_chunks(
                [{"content": "text", "embedding": [0.1]}],
                "guide.pdf",
            )

        collection.add.assert_not_called()


if __name__ == "__main__":
    unittest.main()
