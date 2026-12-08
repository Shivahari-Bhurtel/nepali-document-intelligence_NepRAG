"""Local Qdrant storage behavior tests; databases live in temporary folders."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from langchain_core.documents import Document
from qdrant_client import models

from neprag.qdrant_store import (
    QdrantConfig,
    count_points,
    delete_document,
    document_identity,
    get_point,
    insert_embedded_chunks,
    open_qdrant,
)


class QdrantStoreTests(unittest.TestCase):
    def test_insert_is_repeatable_and_persists_with_citations(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            pdf = root / "book.pdf"
            pdf.write_bytes(b"first PDF content")
            config = QdrantConfig(storage_path=root / "db", collection_name="test")
            chunk = Document(
                page_content="नेपालको साहित्य।",
                metadata={
                    "source": "book.pdf",
                    "page": 7,
                    "printed_page": "५",
                    "chunk_index": 12,
                    "page_chunk_index": 1,
                    "extraction_method": "ocr",
                    "extraction_quality": "review",
                    "review_required": True,
                    "quality_flags": ["ocr_used"],
                },
            )
            vector = [0.25] * 1024

            client = open_qdrant(config)
            info = client.get_collection(config.collection_name)
            self.assertEqual(info.config.params.vectors.size, 1024)
            self.assertEqual(info.config.params.vectors.distance, models.Distance.COSINE)
            ids = insert_embedded_chunks(client, [chunk], [vector], pdf, config=config)
            self.assertEqual(count_points(client, config), 1)
            self.assertEqual(
                insert_embedded_chunks(client, [chunk], [vector], pdf, config=config), ids
            )
            self.assertEqual(count_points(client, config), 1)
            record = get_point(client, ids[0], config)
            self.assertIsNotNone(record)
            payload = record.payload
            self.assertEqual(payload["page_content"], chunk.page_content)
            self.assertEqual(payload["metadata"]["page"], 7)
            self.assertEqual(payload["metadata"]["printed_page"], "५")
            self.assertEqual(payload["metadata"]["quality_flags"], ["ocr_used"])
            client.close()

            reopened = open_qdrant(config)
            self.assertEqual(count_points(reopened, config), 1)
            self.assertIsNotNone(get_point(reopened, ids[0], config))
            reopened.close()

    def test_content_identity_separates_different_pdfs_with_same_name(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            first_dir, second_dir = root / "one", root / "two"
            first_dir.mkdir()
            second_dir.mkdir()
            first = first_dir / "same.pdf"
            second = second_dir / "same.pdf"
            first.write_bytes(b"document one")
            second.write_bytes(b"document two")
            self.assertNotEqual(document_identity(first), document_identity(second))

            config = QdrantConfig(storage_path=root / "db", collection_name="test")
            client = open_qdrant(config)
            chunk = Document(page_content="same page", metadata={"page": 1})
            vector = [0.5] * 1024
            insert_embedded_chunks(client, [chunk], [vector], first, config=config)
            insert_embedded_chunks(client, [chunk], [vector], second, config=config)
            self.assertEqual(count_points(client, config), 2)
            delete_document(client, first, config)
            self.assertEqual(count_points(client, config), 1)
            client.close()

    def test_rejects_wrong_dimension_and_non_finite_vectors(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            pdf = root / "book.pdf"
            pdf.write_bytes(b"PDF")
            config = QdrantConfig(storage_path=root / "db", collection_name="test")
            client = open_qdrant(config)
            chunk = Document(page_content="text", metadata={"page": 1})
            with self.assertRaisesRegex(ValueError, "1024-dimensional"):
                insert_embedded_chunks(client, [chunk], [[0.0]], pdf, config=config)
            with self.assertRaisesRegex(ValueError, "finite"):
                insert_embedded_chunks(
                    client, [chunk], [[float("nan")] * 1024], pdf, config=config
                )
            self.assertEqual(count_points(client, config), 0)
            client.close()


if __name__ == "__main__":
    unittest.main()
