"""Tests for structured performance log routing and payloads."""

from __future__ import annotations

import json
import logging
import unittest

from neprag.performance import log_performance


class PerformanceLoggingTests(unittest.TestCase):
    def test_records_are_emitted_through_the_server_logger_when_root_is_quiet(self) -> None:
        logger = logging.getLogger("neprag.performance.test")
        with self.assertLogs("uvicorn.error", level="INFO") as captured:
            log_performance(logger, "test_event", request_id="request-1", count=2)

        message = captured.output[0].split("neprag.performance ", 1)[1]
        self.assertEqual(
            json.loads(message),
            {"event": "test_event", "request_id": "request-1", "count": 2},
        )


if __name__ == "__main__":
    unittest.main()
