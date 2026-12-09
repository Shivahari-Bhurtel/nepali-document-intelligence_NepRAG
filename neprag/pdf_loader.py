"""Load page-level LangChain Documents from PDFs, using OCR when needed."""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import pymupdf
from langchain_core.documents import Document


_ALLOWED_CONTROLS = {"\n", "\r", "\t", "\f"}
_FOLIO_PATTERN = re.compile(r"^[\(\[\{]?([०-९0-9]{1,4})[\)\]\}]?$")
_HARD_QUALITY_FLAGS = {
    "replacement_character",
    "private_use_character",
    "control_character",
    "native_extraction_error",
}
OCR_RENDER_DPI = 300
OCR_PAGE_SEGMENTATION_MODE = 6


@dataclass
class _TextQuality:
    flags: list[str]
    suspicious_words: int
    words: int
    control_characters: int


@dataclass
class _DocumentProfile:
    text_pages: int = 0
    pages_requiring_ocr: int = 0
    hard_issue_pages: int = 0
    hard_issue_count: int = 0
    pages_with_suspicious_words: int = 0
    suspicious_words: int = 0
    words: int = 0


@dataclass
class _NativePageProfile:
    text: str
    error: str | None
    quality: _TextQuality
    visible_content: bool


def _script_name(character: str) -> str | None:
    """Return a Unicode script hint for a letter, if it has one."""
    if not character.isalpha():
        return None
    name = unicodedata.name(character, "")
    if not name:
        return None
    return name.split()[0]


def _word_has_suspicious_encoding(word: str) -> bool:
    """Find mixed writing systems or symbols embedded inside a word.

    This catches examples such as ``पृ¾वी`` without treating a standalone
    English word or punctuation between words as corruption.
    """
    scripts = {_script_name(character) for character in word}
    scripts.discard(None)
    if len(scripts) > 1:
        return True

    for index, character in enumerate(word[1:-1], start=1):
        category = unicodedata.category(character)
        if category[0] not in {"N", "S"}:
            continue

        before = next(
            (char for char in reversed(word[:index]) if unicodedata.category(char)[0] in {"L", "M"}),
            "",
        )
        after = next(
            (char for char in word[index + 1 :] if unicodedata.category(char)[0] in {"L", "M"}),
            "",
        )
        if before and after and (_script_name(before) or _script_name(after)):
            return True
    return False


def _analyze_native_text(text: str, native_error: str | None = None) -> _TextQuality:
    flags: list[str] = []
    controls = sum(
        ord(character) < 32 and character not in _ALLOWED_CONTROLS
        for character in text
    )
    if "\ufffd" in text:
        flags.append("replacement_character")
    if any("\ue000" <= character <= "\uf8ff" for character in text):
        flags.append("private_use_character")
    if controls:
        flags.append("control_character")
    if native_error:
        flags.append("native_extraction_error")

    words = text.split()
    suspicious_words = sum(_word_has_suspicious_encoding(word) for word in words)
    if suspicious_words:
        flags.append("mixed_script_or_embedded_symbol")
    return _TextQuality(flags, suspicious_words, len(words), controls)


def _read_native_text(page: pymupdf.Page) -> tuple[str, str | None]:
    try:
        return page.get_text("text").strip(), None
    except Exception as error:
        return "", str(error)


def _build_document_profile(
    pdf: pymupdf.Document,
) -> tuple[_DocumentProfile, list[_NativePageProfile], dict[str, float]]:
    """Scan text quality once and retain page text for the extraction pass."""
    profile = _DocumentProfile()
    page_profiles: list[_NativePageProfile] = []
    timings = {
        "page_inspection_seconds": 0.0,
        "native_text_extraction_seconds": 0.0,
        "native_text_quality_seconds": 0.0,
    }
    for page_number in range(len(pdf)):
        inspection_started = perf_counter()
        page = pdf.load_page(page_number)
        timings["page_inspection_seconds"] += perf_counter() - inspection_started
        extraction_started = perf_counter()
        text, error = _read_native_text(page)
        timings["native_text_extraction_seconds"] += perf_counter() - extraction_started
        if not text and not error:
            inspection_started = perf_counter()
            has_visible_content = _has_visible_content(page, text)
            timings["page_inspection_seconds"] += perf_counter() - inspection_started
            page_profiles.append(
                _NativePageProfile(
                    text,
                    error,
                    _TextQuality([], 0, 0, 0),
                    has_visible_content,
                )
            )
            if has_visible_content:
                profile.pages_requiring_ocr += 1
            continue

        profile.text_pages += 1
        quality_started = perf_counter()
        quality = _analyze_native_text(text, error)
        timings["native_text_quality_seconds"] += perf_counter() - quality_started
        page_profiles.append(_NativePageProfile(text, error, quality, True))
        hard_flags = _HARD_QUALITY_FLAGS.intersection(quality.flags)
        if hard_flags:
            profile.hard_issue_pages += 1
            profile.hard_issue_count += max(quality.control_characters, len(hard_flags))
        if quality.suspicious_words:
            profile.pages_with_suspicious_words += 1
            profile.suspicious_words += quality.suspicious_words
        profile.words += quality.words
        page_needs_ocr = bool(
            _HARD_QUALITY_FLAGS.intersection(quality.flags)
            or _page_has_severe_mixed_damage(quality)
        )
        if page_needs_ocr:
            inspection_started = perf_counter()
            visible_content = _has_visible_content(page, text)
            timings["page_inspection_seconds"] += perf_counter() - inspection_started
            if visible_content:
                profile.pages_requiring_ocr += 1
                page_profiles[-1].visible_content = True
    return profile, page_profiles, timings


def _document_layer_is_suspicious(profile: _DocumentProfile) -> bool:
    """Require repeated, meaningful quality evidence before OCRing a whole PDF."""
    repeated_hard_damage = (
        profile.hard_issue_pages >= 2 and profile.hard_issue_count >= 3
    )
    mixed_word_ratio = profile.suspicious_words / max(profile.words, 1)
    repeated_mixed_damage = (
        profile.pages_with_suspicious_words >= 3
        and profile.suspicious_words >= 10
        and mixed_word_ratio >= 0.10
    )
    return repeated_hard_damage or repeated_mixed_damage


def _page_has_severe_mixed_damage(quality: _TextQuality) -> bool:
    return quality.suspicious_words >= 3 and (
        quality.suspicious_words / max(quality.words, 1)
    ) >= 0.10


def _has_visible_content(page: pymupdf.Page, native_text: str) -> bool:
    """Avoid OCR on blank pages while including pages made from scanned images."""
    return bool(native_text.strip() or page.get_images(full=True) or page.get_drawings())


def _check_tesseract(language: str) -> str:
    executable = shutil.which("tesseract")
    if executable is None:
        raise RuntimeError("Tesseract was not found. Install Tesseract and its language data.")
    result = subprocess.run(
        [executable, "--list-langs"], capture_output=True, text=True, check=False
    )
    if result.returncode != 0:
        raise RuntimeError(f"Could not list Tesseract languages: {result.stderr.strip()}")
    available = {line.strip() for line in result.stdout.splitlines()[1:] if line.strip()}
    requested = {part.strip() for part in language.split("+") if part.strip()}
    missing = requested - available
    if missing:
        raise RuntimeError(
            "Tesseract language data is missing: " + ", ".join(sorted(missing))
        )
    if not requested:
        raise ValueError("ocr_language must contain at least one language")
    return executable


def _run_tesseract(image: bytes, executable: str, language: str) -> str:
    result = subprocess.run(
        [
            executable,
            "stdin",
            "stdout",
            "-l",
            language,
            "--psm",
            str(OCR_PAGE_SEGMENTATION_MODE),
        ],
        input=image,
        capture_output=True,
        check=False,
    )
    if result.returncode != 0:
        details = result.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(details or f"Tesseract exited with status {result.returncode}")
    return result.stdout.decode("utf-8", errors="replace").strip()


def _ocr_page(
    page: pymupdf.Page,
    executable: str,
    language: str,
    *,
    timing_callback: Callable[[str, float], None] | None = None,
) -> str:
    render_started = perf_counter()
    image = page.get_pixmap(dpi=OCR_RENDER_DPI, alpha=False).tobytes("png")
    if timing_callback is not None:
        timing_callback("ocr_render_seconds", perf_counter() - render_started)
    tesseract_started = perf_counter()
    try:
        return _run_tesseract(image, executable, language)
    finally:
        if timing_callback is not None:
            timing_callback("tesseract_ocr_seconds", perf_counter() - tesseract_started)


def _numeric_folio(line: str) -> str | None:
    match = _FOLIO_PATTERN.fullmatch(line.strip())
    return match.group(1) if match else None


def _last_numeric_line(text: str) -> str | None:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return _numeric_folio(lines[-1]) if lines else None


def _native_printed_folio(page: pymupdf.Page) -> str | None:
    """Identify a native-text folio only when it is isolated near the bottom."""
    candidates: set[str] = set()
    for word in page.get_text("words"):
        x0, y0, x1, y1, text = word[:5]
        folio = _numeric_folio(text)
        centered = page.rect.width * 0.30 <= (x0 + x1) / 2 <= page.rect.width * 0.70
        near_bottom = y1 >= page.rect.height * 0.82
        if folio and centered and near_bottom:
            candidates.add(folio)
    return candidates.pop() if len(candidates) == 1 else None


def _confirm_ocr_folio(
    page: pymupdf.Page,
    candidate: str | None,
    executable: str,
    language: str,
    *,
    timing_callback: Callable[[str, float], None] | None = None,
) -> str | None:
    """Confirm a text-tail folio candidate with OCR of the rendered bottom margin."""
    if candidate is None:
        return None
    bottom = pymupdf.Rect(
        0,
        page.rect.height * 0.82,
        page.rect.width,
        page.rect.height,
    )
    render_started = perf_counter()
    image = page.get_pixmap(dpi=OCR_RENDER_DPI, clip=bottom, alpha=False).tobytes("png")
    if timing_callback is not None:
        timing_callback("ocr_render_seconds", perf_counter() - render_started)
        timing_callback("folio_confirmation_render_seconds", perf_counter() - render_started)
    tesseract_started = perf_counter()
    try:
        bottom_text = _run_tesseract(image, executable, language)
    finally:
        if timing_callback is not None:
            duration = perf_counter() - tesseract_started
            timing_callback("tesseract_ocr_seconds", duration)
            timing_callback("folio_confirmation_tesseract_seconds", duration)
    return candidate if _last_numeric_line(bottom_text) == candidate else None


def load_pdf(
    path: str | Path,
    *,
    ocr_language: str = "nep+eng",
    timing_callback: Callable[[str, float], None] | None = None,
) -> list[Document]:
    """Load a PDF as one LangChain Document per physical page.

    A first pass checks the text layer for repeated encoding problems and
    caches native text and quality results. The second pass reuses those results
    rather than extracting and analyzing native text again. Cached page text is
    released as each LangChain Document is built. OCR is used for scanned or
    suspicious pages and is always marked for human review.
    """
    pdf_path = Path(path).expanduser()
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF does not exist: {pdf_path}")
    if not pdf_path.is_file():
        raise ValueError(f"PDF path is not a file: {pdf_path}")
    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError(f"Expected a .pdf file: {pdf_path}")

    pdf_open_started = perf_counter()
    try:
        pdf = pymupdf.open(pdf_path)
    except Exception as error:
        raise ValueError(f"Could not open PDF {pdf_path}: {error}") from error
    if timing_callback is not None:
        timing_callback("pdf_open_seconds", perf_counter() - pdf_open_started)

    with pdf:
        if pdf.is_encrypted:
            raise ValueError(f"PDF is encrypted and cannot be read: {pdf_path}")

        native_profile_started = perf_counter()
        profile, page_profiles, profile_timings = _build_document_profile(pdf)
        if timing_callback is not None:
            for stage, duration in profile_timings.items():
                timing_callback(stage, duration)
            timing_callback(
                "native_text_profile_seconds",
                perf_counter() - native_profile_started,
            )
        document_suspicious = _document_layer_is_suspicious(profile)
        has_pages_needing_ocr = bool(
            profile.pages_requiring_ocr
            or (document_suspicious and profile.text_pages)
        )
        tesseract = _check_tesseract(ocr_language) if has_pages_needing_ocr else None
        documents: list[Document] = []

        page_build_started = perf_counter()
        for page_number in range(len(pdf)):
            page = pdf.load_page(page_number)
            page_profile = page_profiles[page_number]
            native_text = page_profile.text
            native_error = page_profile.error
            quality = page_profile.quality
            page_suspicious = bool(
                _HARD_QUALITY_FLAGS.intersection(quality.flags)
                or _page_has_severe_mixed_damage(quality)
                or document_suspicious
            )
            should_ocr = bool(
                tesseract
                and (not native_text or page_suspicious)
                and page_profile.visible_content
            )

            metadata = {
                "source": str(pdf_path.resolve()),
                "source_filename": pdf_path.name,
                "page": page_number + 1,
                "printed_page": None,
                "printed_page_candidate": None,
                "printed_page_method": None,
                "printed_page_confidence": None,
                "extraction_method": "none",
                "extraction_quality": "empty",
                "review_required": False,
                "quality_flags": quality.flags,
                "suspicious_word_count": quality.suspicious_words,
            }

            if should_ocr:
                ocr_started = perf_counter()
                try:
                    text = _ocr_page(
                        page,
                        tesseract,
                        ocr_language,
                        timing_callback=timing_callback,
                    )
                    folio_started = perf_counter()
                    folio_candidate = _last_numeric_line(text)
                    if timing_callback is not None:
                        timing_callback(
                            "folio_detection_seconds",
                            perf_counter() - folio_started,
                        )
                    try:
                        confirmed_folio = _confirm_ocr_folio(
                            page,
                            folio_candidate,
                            tesseract,
                            ocr_language,
                            timing_callback=timing_callback,
                        )
                    except Exception as error:
                        confirmed_folio = None
                        metadata["printed_page_error"] = str(error)
                    metadata.update(
                        extraction_method="ocr",
                        extraction_quality="ocr_needs_review" if text else "ocr_empty_needs_review",
                        review_required=True,
                        ocr_language=ocr_language,
                        printed_page_candidate=folio_candidate,
                        printed_page=confirmed_folio,
                        printed_page_method=("bottom_margin_ocr" if confirmed_folio else None),
                        printed_page_confidence=(
                            "corroborated"
                            if confirmed_folio
                            else "unconfirmed" if folio_candidate else None
                        ),
                    )
                except Exception as error:
                    text = native_text
                    metadata.update(
                        extraction_method="native_untrusted" if text else "none",
                        extraction_quality="failed",
                        review_required=True,
                        extraction_error="; ".join(
                            part for part in (native_error, str(error)) if part
                        ),
                    )
                finally:
                    if timing_callback is not None:
                        timing_callback("ocr_seconds", perf_counter() - ocr_started)
            elif native_text:
                text = native_text
                if quality.flags or document_suspicious:
                    metadata.update(
                        extraction_method="native_untrusted",
                        extraction_quality="native_needs_review",
                        review_required=True,
                    )
                else:
                    metadata.update(
                        extraction_method="native",
                        extraction_quality="native_passed_basic_checks",
                    )
                    folio_started = perf_counter()
                    folio = _native_printed_folio(page)
                    if timing_callback is not None:
                        timing_callback(
                            "folio_detection_seconds",
                            perf_counter() - folio_started,
                        )
                    metadata.update(
                        printed_page=folio,
                        printed_page_method="native_page_position" if folio else None,
                        printed_page_confidence="corroborated" if folio else None,
                    )
            else:
                text = ""

            documents.append(Document(page_content=text, metadata=metadata))
            # The LangChain Document now owns the text; release the cached copy.
            page_profile.text = ""
        if timing_callback is not None:
            timing_callback(
                "page_document_build_seconds",
                perf_counter() - page_build_started,
            )
        return documents


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect page-level PDF extraction.")
    parser.add_argument("pdf", type=Path, help="Path to a PDF file")
    parser.add_argument("--language", default="nep+eng", help="Tesseract languages (default: nep+eng)")
    args = parser.parse_args()

    for document in load_pdf(args.pdf, ocr_language=args.language):
        preview = " ".join(document.page_content.split())[:120]
        print(
            f"PDF page {document.metadata['page']}: "
            f"{document.metadata['extraction_method']} | "
            f"review={document.metadata['review_required']} | {preview}"
        )


if __name__ == "__main__":
    main()
