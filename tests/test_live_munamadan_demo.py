"""Opt-in regression check for the real Muna Madan localhost RAG demo.

Normal unit-test runs only validate the reviewed case record. Set
``NEPRAG_RUN_LIVE_DEMO_TESTS=1`` to send the case to a running NepRAG API,
which must use the real local Qdrant collection and Ollama/Gemma service.
"""

from __future__ import annotations

import json
import os
import re
import unittest
from pathlib import Path

import httpx


ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "evals" / "datasets" / "retrieval_phase2.jsonl"
CASE_ID = "munamadan-journey-and-wait-multi"
EXPECTED_REFERENCES = {
    ("munamadan.pdf", 23, 35),
    ("munamadan.pdf", 26, 40),
}
ABSTENTION = "दिइएको सन्दर्भमा पर्याप्त जानकारी छैन"


def load_demo_case() -> dict[str, object]:
    rows = [
        json.loads(line)
        for line in DATASET.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return next(row for row in rows if row["id"] == CASE_ID)


class MunamadanDemoCaseTests(unittest.TestCase):
    def test_selected_question_and_reviewed_evidence_are_stable(self) -> None:
        case = load_demo_case()
        self.assertEqual(case["question_class"], "answerable")
        self.assertEqual(
            case["question"],
            "मदन हलासाको नजिक पुग्दा कति समय बितेको थियो, र मदन गएको कति महिनापछि मुना आफ्नो पर्खाइबारे चिन्ता गर्छिन्?",
        )
        evidence = {
            (
                item["source_filename"],
                item["physical_page"],
                item["chunk_index"],
            ): item["evidence"]
            for item in case["expected_evidence"]
        }
        self.assertEqual(set(evidence), EXPECTED_REFERENCES)
        self.assertIn("मैहनापछि", evidence[("munamadan.pdf", 23, 35)])
        self.assertIn("छ महिना", evidence[("munamadan.pdf", 26, 40)])


@unittest.skipUnless(
    os.getenv("NEPRAG_RUN_LIVE_DEMO_TESTS") == "1",
    "requires an explicitly enabled live FastAPI, Qdrant, and Ollama setup",
)
class LiveMunamadanDemoTests(unittest.TestCase):
    def test_real_chat_returns_grounded_answer_and_both_page_citations(self) -> None:
        case = load_demo_case()
        base_url = os.getenv(
            "NEPRAG_LIVE_DEMO_API_URL", "http://127.0.0.1:8000"
        ).rstrip("/")

        with httpx.Client(timeout=180.0) as client:
            health = client.get(f"{base_url}/health")
            health.raise_for_status()
            self.assertEqual(health.json().get("generation_status"), "available")

            documents_response = client.get(f"{base_url}/documents")
            documents_response.raise_for_status()
            filenames = {
                item.get("filename")
                for item in documents_response.json().get("documents", [])
            }
            self.assertIn("munamadan.pdf", filenames)

            response = client.post(
                f"{base_url}/chat", json={"question": case["question"]}
            )
            response.raise_for_status()

        body = response.json()
        answer = body["answer"]
        self.assertEqual(body.get("model_name"), "gemma4:e4b")
        self.assertNotIn(ABSTENTION, answer)
        self.assertRegex(answer, re.compile(r"(?:एक|१)\s*(?:मैहना|महिना)", re.UNICODE))
        self.assertRegex(answer, re.compile(r"छ\s*(?:मैहना|महिना)", re.UNICODE))

        def reference_key(item: dict[str, object]) -> tuple[object, object, object]:
            return (
                item.get("source_filename"),
                item.get("physical_page"),
                item.get("chunk_index"),
            )

        source_references = {
            reference_key(item) for item in body.get("source_references", [])
        }
        citations = body.get("citations", [])
        citation_references = {reference_key(item) for item in citations}
        self.assertTrue(EXPECTED_REFERENCES.issubset(source_references))
        self.assertTrue(EXPECTED_REFERENCES.issubset(citation_references))

        cited_ids = {item["reference_id"] for item in citations}
        answer_ids = {
            int(value) for value in re.findall(r"\[(\d+)\]", answer)
        }
        self.assertTrue(answer_ids)
        self.assertTrue(answer_ids.issubset(cited_ids))


if __name__ == "__main__":
    unittest.main()
