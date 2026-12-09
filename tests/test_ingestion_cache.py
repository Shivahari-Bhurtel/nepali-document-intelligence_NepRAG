"""Persistent ingestion cache behavior and invalidation tests."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from langchain_core.documents import Document

from neprag.ingestion_cache import IngestionCache


class IngestionCacheTests(unittest.TestCase):
    def test_json_and_documents_survive_cache_recreation(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "cache.sqlite3"
            first = IngestionCache(path)
            key = first.make_key("pages", {"sha256": "abc", "ocr_language": "nep+eng"})
            pages = [
                Document(
                    page_content="नेपालको इतिहास।",
                    metadata={"page": 3, "source_filename": "book.pdf", "review_required": True},
                )
            ]
            self.assertTrue(first.put_documents(key, pages))
            self.assertTrue(first.put("indexed", {"point_ids": ["point-1"], "count": 1}))

            reopened = IngestionCache(path)
            loaded = reopened.get_documents(key)
            self.assertEqual(loaded, pages)
            self.assertEqual(reopened.get("indexed"), {"point_ids": ["point-1"], "count": 1})
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)

    def test_keys_change_when_relevant_configuration_changes(self):
        self.assertNotEqual(
            IngestionCache.make_key("pages", {"sha256": "same", "ocr_language": "nep"}),
            IngestionCache.make_key("pages", {"sha256": "same", "ocr_language": "eng"}),
        )
        self.assertNotEqual(
            IngestionCache.make_key("chunks", {"model": "premmm/nepali-embedder-v1", "size": 220}),
            IngestionCache.make_key("chunks", {"model": "premmm/nepali-embedder-v1", "size": 200}),
        )
        self.assertNotEqual(
            IngestionCache.make_key("chunks", {"model": "premmm/nepali-embedder-v1", "dimension": 768}),
            IngestionCache.make_key("chunks", {"model": "BAAI/bge-m3", "dimension": 1024}),
        )

    def test_disabled_cache_does_not_read_or_write(self):
        with tempfile.TemporaryDirectory() as temporary:
            cache = IngestionCache(Path(temporary) / "disabled.sqlite3", enabled=False)
            self.assertIsNone(cache.get("key"))
            self.assertFalse(cache.put("key", {"value": 1}))
            self.assertFalse(cache.path.exists())


if __name__ == "__main__":
    unittest.main()
