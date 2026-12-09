"""Validate NepRAG evaluation JSONL without changing the input file.

The validator accepts the historical v2 schema and the extended v3 schema.
Legacy records receive warnings for fields that did not exist in v2; v3
records must provide answerability reasons and source-verification rationales.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any


VALID_SOURCES = frozenset(
    {
        "champa_print.pdf",
        "LaxmiPrasadDevkota2025BS_ShakuntalaMahakavya.pdf",
        "sahityaras-aananda-sataka.pdf",
        "sahityaras-prithviraj-chauhan.pdf",
    }
)
VALID_CATEGORIES = frozenset(
    {
        "direct-factual",
        "paraphrased",
        "poetry-detail",
        "plot-event",
        "character",
        "character-location",
        "authorship",
        "title-identification",
        "event",
        "multi-section",
        "multi-page",
        "multi-passage",
        "conceptual",
        "relationship",
        "sequence",
        "nepali-word-form",
        "spelling-variation",
        "metadata",
        "ambiguous",
        "unanswerable",
    }
)
VALID_ANSWERABILITY = frozenset({"answerable", "unanswerable", "ambiguous"})
VALID_BEHAVIORS = frozenset({"answer", "abstain", "clarify"})
MULTI_EVIDENCE_CATEGORIES = frozenset({"multi-section", "multi-page", "multi-passage"})


@dataclass(frozen=True)
class ValidationIssue:
    severity: str
    location: str
    message: str

    def __str__(self) -> str:
        return f"{self.severity}: {self.location}: {self.message}"


@dataclass
class ValidationReport:
    path: Path
    records: int = 0
    errors: list[ValidationIssue] = field(default_factory=list)
    warnings: list[ValidationIssue] = field(default_factory=list)

    @property
    def valid(self) -> bool:
        return not self.errors


def _normalise_question(value: str) -> str:
    value = unicodedata.normalize("NFC", value).casefold()
    return re.sub(r"\s+", " ", value).strip()


def validate_records(
    records: list[Any],
    *,
    path: Path = Path("<memory>"),
    page_counts: dict[str, int] | None = None,
    near_duplicate_threshold: float = 0.90,
) -> ValidationReport:
    """Validate parsed records; `page_counts` enables source-page upper bounds."""
    report = ValidationReport(path=path, records=len(records))
    page_counts = page_counts or {}
    identifiers: dict[str, int] = {}
    normalised_questions: dict[str, tuple[str, int]] = {}
    question_rows: list[tuple[str, str, int]] = []
    evidence_owners: dict[tuple[str, int, int | None], list[str]] = {}

    def error(line: int, message: str) -> None:
        report.errors.append(ValidationIssue("ERROR", f"{path}:{line}", message))

    def warning(line: int, message: str) -> None:
        report.warnings.append(ValidationIssue("WARNING", f"{path}:{line}", message))

    for line, item in enumerate(records, start=1):
        if not isinstance(item, dict):
            error(line, "record must be a JSON object")
            continue

        item_id = item.get("id")
        if not isinstance(item_id, str) or not item_id.strip():
            error(line, "id must be a non-empty string")
            item_id = f"<line-{line}>"
        elif item_id in identifiers:
            error(line, f"duplicate id {item_id!r}; first seen on line {identifiers[item_id]}")
        else:
            identifiers[item_id] = line

        question = item.get("question")
        if not isinstance(question, str) or not question.strip():
            error(line, "question must be a non-empty string")
        else:
            normalised = _normalise_question(question)
            if normalised in normalised_questions:
                earlier_id, earlier_line = normalised_questions[normalised]
                error(line, f"duplicate normalized question; also {earlier_id!r} on line {earlier_line}")
            else:
                normalised_questions[normalised] = (str(item_id), line)
            question_rows.append((str(item_id), normalised, line))

        category = item.get("category")
        if not isinstance(category, str) or category not in VALID_CATEGORIES:
            error(line, f"category must be one of the supported labels: {', '.join(sorted(VALID_CATEGORIES))}")

        schema_version = item.get("schema_version", 2)
        if schema_version not in (2, 3):
            error(line, "schema_version must be 2 or 3")
            schema_version = 2

        legacy_answerable = item.get("answerable")
        # v3's canonical field is question_class.  Accept the earlier
        # answerability spelling as a compatibility alias for draft v3 files.
        answerability = item.get("question_class", item.get("answerability"))
        if schema_version == 2:
            if not isinstance(legacy_answerable, bool):
                error(line, "v2 answerable must be a boolean")
                is_answerable = False
                answerability = None
            else:
                is_answerable = legacy_answerable
                answerability = "answerable" if is_answerable else "unanswerable"
                warning(line, "v2 item is missing v3 answerability metadata and reason fields")
        else:
            if answerability not in VALID_ANSWERABILITY:
                error(line, "v3 question_class must be answerable, unanswerable, or ambiguous")
                answerability = None
            is_answerable = answerability == "answerable"
            if not isinstance(legacy_answerable, bool):
                error(line, "v3 answerable compatibility field must be a boolean")
            elif legacy_answerable != is_answerable:
                error(line, "answerable conflicts with answerability")
            behavior = item.get("expected_behavior")
            expected_behavior = {
                "answerable": "answer",
                "unanswerable": "abstain",
                "ambiguous": "clarify",
            }.get(answerability)
            if behavior not in VALID_BEHAVIORS or behavior != expected_behavior:
                error(line, f"expected_behavior must be {expected_behavior!r} for {answerability!r}")

        if is_answerable:
            answer = item.get("expected_answer")
            if not isinstance(answer, str) or not answer.strip():
                error(line, "answerable item must have a non-empty expected_answer")
        elif item.get("expected_answer") not in (None, ""):
            error(line, "unanswerable/ambiguous item must not claim a single expected_answer")

        reason = item.get("answerability_reason")
        if answerability in {"unanswerable", "ambiguous"} and (
            not isinstance(reason, str) or not reason.strip()
        ):
            if schema_version == 3:
                error(line, "v3 unanswerable/ambiguous item needs answerability_reason")
            else:
                warning(line, "legacy negative item has no explicit reason/missing-information note")

        evidence = item.get("expected_evidence")
        if not isinstance(evidence, list):
            error(line, "expected_evidence must be a list")
            evidence = []
        if is_answerable and not evidence:
            error(line, "answerable item must include at least one evidence record")
        if answerability in {"unanswerable", "ambiguous"} and evidence:
            warning(line, "negative/ambiguous item contains evidence; verify it does not answer the question")
        distinct_pages: set[tuple[str, int]] = set()
        for evidence_index, span in enumerate(evidence, start=1):
            loc = f"evidence[{evidence_index}]"
            if not isinstance(span, dict):
                error(line, f"{loc} must be a JSON object")
                continue
            filename = span.get("source_filename")
            if not isinstance(filename, str) or filename not in VALID_SOURCES:
                error(line, f"{loc}.source_filename must name one of the four corpus PDFs")
                filename = None
            page = span.get("physical_page")
            if not isinstance(page, int) or isinstance(page, bool) or page < 1:
                error(line, f"{loc}.physical_page must be a positive integer")
                page = None
            elif filename in page_counts and page > page_counts[filename]:
                error(line, f"{loc}.physical_page {page} exceeds {filename}'s {page_counts[filename]} pages")
            chunk = span.get("chunk_index")
            if chunk is not None and (
                not isinstance(chunk, int) or isinstance(chunk, bool) or chunk < 0
            ):
                error(line, f"{loc}.chunk_index must be a non-negative integer when supplied")
            snippet = span.get("evidence")
            if not isinstance(snippet, str) or not snippet.strip():
                error(line, f"{loc}.evidence must be a non-empty source snippet")
            if is_answerable and schema_version == 3:
                rationale = span.get("verification_rationale")
                if not isinstance(rationale, str) or not rationale.strip():
                    error(line, f"v3 {loc} needs a verification_rationale")
                verification = span.get("verification")
                if verification != "source_visual":
                    error(line, f"v3 {loc}.verification must be 'source_visual'")
            if filename is not None and page is not None:
                distinct_pages.add((filename, page))
                if isinstance(chunk, int) and not isinstance(chunk, bool):
                    evidence_owners.setdefault((filename, page, chunk), []).append(str(item_id))

        if category in MULTI_EVIDENCE_CATEGORIES and is_answerable and len(distinct_pages) < 2:
            error(line, f"{category} item must identify evidence on at least two physical pages")

    for item_id, normalised, line in question_rows:
        for other_id, other_normalised, other_line in question_rows:
            if other_line <= line:
                continue
            ratio = SequenceMatcher(None, normalised, other_normalised).ratio()
            if ratio >= near_duplicate_threshold:
                warning(line, f"question {item_id!r} may be near-duplicate of {other_id!r} (similarity {ratio:.2f})")

    for (filename, page, chunk), owners in evidence_owners.items():
        unique_owners = sorted(set(owners))
        if len(unique_owners) > 1:
            warning(identifiers.get(unique_owners[0], 1), f"evidence reused by {', '.join(unique_owners)} at {filename} p.{page} chunk {chunk}")

    return report


def read_jsonl(path: Path) -> tuple[list[Any], list[ValidationIssue]]:
    records: list[Any] = []
    errors: list[ValidationIssue] = []
    try:
        with path.open("r", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, start=1):
                if not line.strip():
                    continue
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    errors.append(ValidationIssue("ERROR", f"{path}:{line_number}", f"invalid JSON: {exc.msg}"))
    except OSError as exc:
        errors.append(ValidationIssue("ERROR", str(path), f"cannot read dataset: {exc}"))
    return records, errors


def load_pdf_page_counts(pdf_dir: Path) -> tuple[dict[str, int], str | None]:
    """Read source PDF page counts without modifying the PDFs."""
    try:
        import pymupdf
    except ImportError:
        return {}, "PyMuPDF is unavailable; PDF page upper bounds were not checked"
    counts: dict[str, int] = {}
    for filename in sorted(VALID_SOURCES):
        path = pdf_dir / filename
        if not path.is_file():
            return counts, f"source PDF is unavailable for page-bound check: {path}"
        try:
            with pymupdf.open(path) as document:
                counts[filename] = len(document)
        except Exception as exc:  # Report as a validation warning; never mutate the PDF.
            return counts, f"could not read page count for {path}: {exc}"
    return counts, None


def validate_file(path: Path, *, page_counts: dict[str, int] | None = None) -> ValidationReport:
    records, parse_issues = read_jsonl(path)
    report = validate_records(records, path=path, page_counts=page_counts)
    report.errors[:0] = parse_issues
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, nargs="+", help="JSONL dataset file(s); input is read-only")
    parser.add_argument("--pdf-dir", type=Path, default=None, help="check physical page upper bounds from source PDFs")
    parser.add_argument("--no-pdf-check", action="store_true", help="skip optional PDF page-count checks")
    args = parser.parse_args(argv)

    page_counts: dict[str, int] | None = None
    page_check_warning: str | None = None
    if not args.no_pdf_check:
        pdf_dir = args.pdf_dir or (Path(__file__).resolve().parent.parent / "data" / "raw")
        if pdf_dir.exists():
            page_counts, page_check_warning = load_pdf_page_counts(pdf_dir)
        else:
            page_check_warning = f"PDF directory is unavailable; page upper bounds were not checked: {pdf_dir}"

    failed = False
    for dataset in args.dataset:
        report = validate_file(dataset, page_counts=page_counts)
        print(f"{dataset}: {report.records} record(s), {len(report.errors)} error(s), {len(report.warnings)} warning(s)")
        for issue in report.errors + report.warnings:
            print(issue)
        if page_check_warning:
            print(f"WARNING: {page_check_warning}")
        failed |= not report.valid
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
