"""Small persistent SQLite cache for deterministic PDF ingestion stages."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import sqlite3
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from langchain_core.documents import Document


logger = logging.getLogger(__name__)
CACHE_SCHEMA_VERSION = 1
DEFAULT_CACHE_PATH = (
    Path(__file__).resolve().parent.parent
    / "data"
    / "ingestion_cache"
    / "cache.sqlite3"
)


class IngestionCache:
    """JSON-only, restart-persistent cache; no model vectors or pickle data."""

    def __init__(self, path: str | Path = DEFAULT_CACHE_PATH, *, enabled: bool = True):
        self.path = Path(path).expanduser()
        self.enabled = enabled

    @classmethod
    def from_env(cls) -> IngestionCache:
        """Read cache path and enable flag from process environment."""
        path = os.getenv("NEPRAG_INGESTION_CACHE_PATH", str(DEFAULT_CACHE_PATH)).strip()
        enabled = os.getenv("NEPRAG_INGESTION_CACHE_ENABLED", "true").strip().lower()
        return cls(path or DEFAULT_CACHE_PATH, enabled=enabled not in {"0", "false", "no", "off"})

    @staticmethod
    def make_key(stage: str, configuration: Mapping[str, Any]) -> str:
        """Hash a stage namespace and complete configuration into a stable key."""
        payload = json.dumps(
            {
                "schema": CACHE_SCHEMA_VERSION,
                "stage": stage,
                "configuration": configuration,
            },
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
            default=str,
        ).encode("utf-8")
        return f"{stage}:v{CACHE_SCHEMA_VERSION}:{hashlib.sha256(payload).hexdigest()}"

    def _connect(self) -> sqlite3.Connection:
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        connection = sqlite3.connect(self.path, timeout=30.0)
        try:
            connection.execute("PRAGMA busy_timeout = 30000")
            connection.execute("PRAGMA journal_mode = WAL")
            connection.execute("PRAGMA synchronous = NORMAL")
            connection.execute(
                "CREATE TABLE IF NOT EXISTS cache_entries ("
                "cache_key TEXT PRIMARY KEY, value_json TEXT NOT NULL, updated_at TEXT "
                "NOT NULL DEFAULT CURRENT_TIMESTAMP)"
            )
            try:
                os.chmod(self.path, 0o600)
            except OSError:
                pass
            return connection
        except Exception:
            connection.close()
            raise

    def get(self, key: str) -> Any | None:
        if not self.enabled:
            return None
        connection: sqlite3.Connection | None = None
        try:
            connection = self._connect()
            row = connection.execute(
                "SELECT value_json FROM cache_entries WHERE cache_key = ?", (key,)
            ).fetchone()
            return json.loads(row[0]) if row else None
        except (OSError, sqlite3.Error, json.JSONDecodeError, TypeError) as error:
            logger.warning("Ingestion cache read failed (%s)", type(error).__name__)
            return None
        finally:
            if connection is not None:
                connection.close()

    def put(self, key: str, value: Any) -> bool:
        if not self.enabled:
            return False
        connection: sqlite3.Connection | None = None
        try:
            serialized = json.dumps(
                value,
                ensure_ascii=False,
                separators=(",", ":"),
                allow_nan=False,
                default=str,
            )
            connection = self._connect()
            with connection:
                connection.execute(
                    "INSERT INTO cache_entries(cache_key, value_json, updated_at) "
                    "VALUES (?, ?, CURRENT_TIMESTAMP) "
                    "ON CONFLICT(cache_key) DO UPDATE SET "
                    "value_json = excluded.value_json, updated_at = CURRENT_TIMESTAMP",
                    (key, serialized),
                )
            return True
        except (OSError, sqlite3.Error, TypeError, ValueError) as error:
            logger.warning("Ingestion cache write failed (%s)", type(error).__name__)
            return False
        finally:
            if connection is not None:
                connection.close()

    def get_documents(self, key: str) -> list[Document] | None:
        value = self.get(key)
        if value is None:
            return None
        try:
            if not isinstance(value, list):
                raise ValueError("cached documents must be a list")
            documents = []
            for item in value:
                if not isinstance(item, dict):
                    raise ValueError("cached document entry must be an object")
                text = item["page_content"]
                metadata = item["metadata"]
                if not isinstance(text, str) or not isinstance(metadata, dict):
                    raise ValueError("cached document content or metadata is invalid")
                documents.append(
                    Document(
                        id=item.get("id"),
                        page_content=text,
                        metadata=metadata,
                    )
                )
            return documents
        except (KeyError, TypeError, ValueError) as error:
            logger.warning("Ingestion cache document entry is invalid (%s)", type(error).__name__)
            return None

    def put_documents(self, key: str, documents: Sequence[Document]) -> bool:
        return self.put(
            key,
            [
                {
                    "id": document.id,
                    "page_content": document.page_content,
                    "metadata": document.metadata,
                }
                for document in documents
            ],
        )
