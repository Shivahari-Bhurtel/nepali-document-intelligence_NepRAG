"""The fixed NepRAG book corpus served by the application."""

SUPPORTED_BOOK_FILENAMES = frozenset(
    {
        "munamadan.pdf",
        "champa_print.pdf",
        "LaxmiPrasadDevkota2025BS_ShakuntalaMahakavya.pdf",
    }
)

# Exact SHA-256 document identities from the approved original PDFs. This
# prevents another file with a reused filename from entering the RAG context.
SUPPORTED_BOOK_DOCUMENT_IDS = frozenset(
    {
        "be284cf1cbf67cbea643e3c869ef6d577be2229cb88f1d571ea54bc4e2647393",
        "0238ea545ea0a1d31d121fb7d6ab0a4b75186432200b854890cf734aa3a4ba32",
        "e10d8c7667ca64706a2708cbd7820101771181c0c39becdaeda1d7cba1f39e1d",
    }
)

# Verified title-page/metadata facts used only when the corresponding text is
# present in the retrieved, cited passage.
BOOK_AUTHORS = {
    "munamadan.pdf": "लक्ष्मीप्रसाद देवकोटा",
    "champa_print.pdf": "लक्ष्मीप्रसाद देवकोटा",
    "LaxmiPrasadDevkota2025BS_ShakuntalaMahakavya.pdf": "लक्ष्मीप्रसाद देवकोटा",
}
