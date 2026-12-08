"""Structured performance logging shared by NepRAG pipeline stages."""

from __future__ import annotations

import json
import logging
from typing import Any


def log_performance(logger: logging.Logger, event: str, **fields: Any) -> None:
    """Write one JSON performance record without document or question contents."""
    record = {"event": event, **fields}
    target_logger = logger
    if not target_logger.isEnabledFor(logging.INFO):
        server_logger = logging.getLogger("uvicorn.error")
        if server_logger.isEnabledFor(logging.INFO):
            target_logger = server_logger
    target_logger.info(
        "neprag.performance %s",
        json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False),
    )
