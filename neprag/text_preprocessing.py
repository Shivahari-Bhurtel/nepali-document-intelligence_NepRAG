"""Conservatively normalize text in page-level LangChain Documents."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable
from copy import deepcopy

from langchain_core.documents import Document


_REPEATED_SPACES = re.compile(r" {2,}")
_EXCESSIVE_BLANK_LINES = re.compile(r"\n{3,}")


def preprocess_text(text: str) -> str:
    """Normalize Unicode and obvious whitespace/extraction noise.

    NFC combines only canonically equivalent sequences. Devanagari joiners,
    punctuation, replacement characters, and unusual visible symbols are kept.
    Nonprinting C0/C1 controls become spaces; line breaks remain structural.
    """
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    cleaned_characters = []
    for character in text:
        category = unicodedata.category(character)
        if category == "Cc" and character != "\n":
            cleaned_characters.append(" ")
        elif category == "Zs":
            cleaned_characters.append(" ")
        else:
            cleaned_characters.append(character)

    lines = []
    for line in "".join(cleaned_characters).split("\n"):
        line = _REPEATED_SPACES.sub(" ", line).rstrip()
        lines.append(line)

    text = "\n".join(lines)
    text = _EXCESSIVE_BLANK_LINES.sub("\n\n", text)
    return text.strip()


def preprocess_documents(documents: Iterable[Document]) -> list[Document]:
    """Return new Documents with normalized content and copied metadata."""
    processed = []
    for document in documents:
        if not isinstance(document, Document):
            raise TypeError("preprocess_documents expects LangChain Document objects")

        processed.append(
            Document(
                id=document.id,
                page_content=preprocess_text(document.page_content),
                metadata=deepcopy(document.metadata),
            )
        )
    return processed
