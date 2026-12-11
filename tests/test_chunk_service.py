import unittest

from app.services.chunk_service import (
    create_document_chunks,
    split_text_into_chunks,
)


class SplitTextIntoChunksTests(unittest.TestCase):
    def test_chunks_overlap_and_cover_input(self):
        text = "a" * 11

        chunks = split_text_into_chunks(text, chunk_size=6, overlap=2)

        self.assertEqual(chunks, ["a" * 6, "a" * 6, "a" * 3])
        self.assertEqual("".join(
            chunk if index == 0 else chunk[2:]
            for index, chunk in enumerate(chunks)
        ), text)

    def test_rejects_invalid_chunk_parameters(self):
        with self.assertRaises(ValueError):
            split_text_into_chunks("text", chunk_size=0)

        with self.assertRaises(ValueError):
            split_text_into_chunks("text", chunk_size=4, overlap=4)

    def test_create_document_chunks_preserves_page_and_chunk_numbers(self):
        chunks = create_document_chunks([
            {"page_number": 2, "content": "A" * 1200},
            {"page_number": 3, "content": "A short page."},
        ])

        self.assertEqual(chunks[0]["page_number"], 2)
        self.assertEqual(chunks[0]["chunk_number"], 1)
        self.assertEqual(chunks[1]["page_number"], 2)
        self.assertEqual(chunks[1]["chunk_number"], 2)
        self.assertEqual(chunks[2]["page_number"], 3)
        self.assertEqual(chunks[2]["chunk_number"], 1)
        self.assertTrue(all(chunk["content"].strip() for chunk in chunks))

    def test_create_document_chunks_rejects_blank_pages(self):
        with self.assertRaisesRegex(ValueError, "no extractable text"):
            create_document_chunks([
                {"page_number": 1, "content": "  \n"},
            ])


if __name__ == "__main__":
    unittest.main()
