"""Local Qdrant storage behavior tests; databases live in temporary folders."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

from langchain_core.documents import Document
from qdrant_client import QdrantClient, models

from neprag.embedding import EMBEDDING_DIMENSION, EMBEDDING_MODEL
from neprag.qdrant_store import (
    LEGACY_BGE_COLLECTION_NAME,
    QdrantConfig,
    count_points,
    delete_document,
    document_identity,
    existing_chunk_vectors,
    get_point,
    insert_embedded_chunks,
    open_qdrant,
    point_ids_exist,
    remove_stale_document_points,
    verify_indexed_chunks,
)


class QdrantStoreTests(unittest.TestCase):
    def test_default_collection_is_nepali_model_and_768_dimensions(self) -> None:
        config = QdrantConfig()
        self.assertEqual(config.embedding_model, EMBEDDING_MODEL)
        self.assertEqual(config.collection_name, "neprag_chunks_nepali_v1")
        self.assertEqual(config.vector_size, EMBEDDING_DIMENSION)
        self.assertEqual(
            QdrantConfig(collection_version="v2").collection_name,
            "neprag_chunks_nepali_v2",
        )
        with self.assertRaisesRegex(ValueError, "retained as a backup"):
            QdrantConfig(collection_name=LEGACY_BGE_COLLECTION_NAME)
        with self.assertRaisesRegex(ValueError, "must use 768 dimensions"):
            QdrantConfig(collection_name="bad_dimension", vector_size=1024)

    def test_nepali_collection_is_isolated_and_legacy_vectors_are_preserved(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            pdf = root / "book.pdf"
            pdf.write_bytes(b"book")
            storage = root / "db"
            storage.mkdir()
            legacy = QdrantClient(path=str(storage))
            legacy.create_collection(
                collection_name=LEGACY_BGE_COLLECTION_NAME,
                vectors_config=models.VectorParams(size=1024, distance=models.Distance.COSINE),
            )
            legacy.upsert(
                collection_name=LEGACY_BGE_COLLECTION_NAME,
                points=[
                    models.PointStruct(
                        id="00000000-0000-0000-0000-000000000001",
                        vector=[0.25] * 1024,
                    )
                ],
                wait=True,
            )
            legacy.close()

            config = QdrantConfig(storage_path=storage)
            chunk = Document(page_content="नेपाल", metadata={"page": 1})
            client = open_qdrant(config)
            self.assertEqual(count_points(client, config), 0)
            insert_embedded_chunks(
                client,
                [chunk],
                [[0.5] * EMBEDDING_DIMENSION],
                pdf,
                config=config,
            )
            self.assertEqual(count_points(client, config), 1)
            client.close()

            check = QdrantClient(path=str(storage))
            self.assertEqual(check.count(LEGACY_BGE_COLLECTION_NAME, exact=True).count, 1)
            self.assertEqual(
                check.get_collection(LEGACY_BGE_COLLECTION_NAME).config.params.vectors.size,
                1024,
            )
            self.assertEqual(check.count(config.collection_name, exact=True).count, 1)
            check.close()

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
            vector = [0.25] * EMBEDDING_DIMENSION

            client = open_qdrant(config)
            info = client.get_collection(config.collection_name)
            self.assertEqual(info.config.params.vectors.size, EMBEDDING_DIMENSION)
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

    def test_stale_document_points_are_removed_only_after_replacement_ids_exist(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            pdf = root / "book.pdf"
            pdf.write_bytes(b"document content")
            config = QdrantConfig(storage_path=root / "db", collection_name="test")
            client = open_qdrant(config)
            old_chunk = Document(
                page_content="पुरानो OCR पाठ",
                metadata={"page": 1, "page_chunk_index": 0, "chunk_start_index": 0},
            )
            new_chunk = Document(
                page_content="सच्याइएको OCR पाठ",
                metadata={"page": 1, "page_chunk_index": 0, "chunk_start_index": 0},
            )
            old_ids = insert_embedded_chunks(
                client, [old_chunk], [[0.1] * EMBEDDING_DIMENSION], pdf, config=config
            )
            document_id = document_identity(pdf)
            new_ids = insert_embedded_chunks(
                client,
                [new_chunk],
                [[0.2] * EMBEDDING_DIMENSION],
                pdf,
                config=config,
                document_id=document_id,
            )
            removed = remove_stale_document_points(client, document_id, new_ids, config)
            self.assertEqual(removed, 1)
            self.assertEqual(count_points(client, config), 1)
            self.assertTrue(point_ids_exist(client, new_ids, config))
            self.assertFalse(point_ids_exist(client, old_ids, config))
            client.close()

    def test_existing_vectors_reuse_only_when_id_and_payload_text_match(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            pdf = root / "book.pdf"
            pdf.write_bytes(b"document content")
            config = QdrantConfig(storage_path=root / "db", collection_name="test")
            client = open_qdrant(config)
            unchanged = Document(
                page_content="अपरिवर्तित पाठ",
                metadata={"page": 1, "page_chunk_index": 0, "chunk_start_index": 0},
            )
            changed = Document(
                page_content="सच्याइएको पाठ",
                metadata={"page": 1, "page_chunk_index": 1, "chunk_start_index": 20},
            )
            ids = insert_embedded_chunks(
                client,
                [unchanged],
                [[0.25] * EMBEDDING_DIMENSION],
                pdf,
                config=config,
            )
            reuse = existing_chunk_vectors(
                client,
                [unchanged, changed],
                ids + ["00000000-0000-0000-0000-000000000001"],
                config,
            )
            self.assertEqual(list(reuse), [ids[0]])
            self.assertTrue(
                all(
                    math.isclose(value, 1 / math.sqrt(EMBEDDING_DIMENSION), rel_tol=1e-6)
                    for value in reuse[ids[0]]
                )
            )
            client.close()

    def test_verify_indexed_chunks_checks_payload_and_normalized_vector(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            pdf = root / "book.pdf"
            pdf.write_bytes(b"verified document")
            config = QdrantConfig(storage_path=root / "db", collection_name="verify")
            client = open_qdrant(config)
            chunk = Document(
                page_content="सच्याइएको पाठ।",
                metadata={
                    "source_filename": pdf.name,
                    "page": 3,
                    "page_chunk_index": 0,
                    "chunk_start_index": 0,
                },
            )
            vector = [1 / math.sqrt(EMBEDDING_DIMENSION)] * EMBEDDING_DIMENSION
            document_id = document_identity(pdf)
            point_ids = insert_embedded_chunks(
                client,
                [chunk],
                [vector],
                pdf,
                config=config,
                document_id=document_id,
            )

            verify_indexed_chunks(
                client, [chunk], point_ids, document_id, config
            )
            with self.assertRaisesRegex(ValueError, "deterministic chunk IDs"):
                verify_indexed_chunks(
                    client,
                    [chunk],
                    ["00000000-0000-0000-0000-000000000099"],
                    document_id,
                    config,
                )
            client.set_payload(
                collection_name=config.collection_name,
                payload={"page_content": "गलत पाठ"},
                points=point_ids,
                wait=True,
            )
            with self.assertRaisesRegex(RuntimeError, "text mismatch"):
                verify_indexed_chunks(
                    client,
                    [chunk],
                    point_ids,
                    document_id,
                    config,
                )
            client.close()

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
            vector = [0.5] * EMBEDDING_DIMENSION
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
            with self.assertRaisesRegex(ValueError, "768-dimensional"):
                insert_embedded_chunks(client, [chunk], [[0.0]], pdf, config=config)
            with self.assertRaisesRegex(ValueError, "finite"):
                insert_embedded_chunks(
                    client,
                    [chunk],
                    [[float("nan")] * EMBEDDING_DIMENSION],
                    pdf,
                    config=config,
                )
            self.assertEqual(count_points(client, config), 0)
            client.close()

    def test_qdrant_upserts_are_bounded_and_existing_point_ids_are_verified(self) -> None:
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            pdf = root / "book.pdf"
            pdf.write_bytes(b"PDF")
            config = QdrantConfig(
                storage_path=root / "db",
                collection_name="batched",
                batch_size=2,
            )
            chunks = [
                Document(
                    page_content=f"page text {index}",
                    metadata={"page": 1, "page_chunk_index": index, "chunk_start_index": index},
                )
                for index in range(5)
            ]
            vectors = [[0.25] * EMBEDDING_DIMENSION for _ in chunks]
            client = open_qdrant(config)
            with patch.object(client, "upsert", wraps=client.upsert) as upsert:
                point_ids = insert_embedded_chunks(
                    client, chunks, vectors, pdf, config=config
                )
            self.assertEqual(
                [len(call.kwargs["points"]) for call in upsert.call_args_list],
                [2, 2, 1],
            )
            self.assertTrue(point_ids_exist(client, point_ids, config))
            client.delete(
                collection_name=config.collection_name,
                points_selector=models.PointIdsList(points=[point_ids[0]]),
                wait=True,
            )
            self.assertFalse(point_ids_exist(client, point_ids, config))
            client.close()


if __name__ == "__main__":
    unittest.main()
