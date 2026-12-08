"""Tests for batched LangChain BGE-M3 embedding support."""

import unittest

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from neprag.embedding import DEFAULT_BATCH_SIZE, EmbeddingConfig, embed_chunks


class FakeEmbeddings(Embeddings):
    def __init__(self, dimension: int = 3, *, output=None):
        self.dimension = dimension
        self.output = output
        self.batches = []

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.batches.append(list(texts))
        if self.output is not None:
            return self.output(len(texts))
        return [[float(len(text)), 0.5, 1.0][: self.dimension] for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return [float(len(text)), 0.5, 1.0][: self.dimension]


class EmbeddingConfigTests(unittest.TestCase):
    def test_bge_m3_defaults_and_configuration(self):
        config = EmbeddingConfig()
        self.assertEqual(config.model_name, "BAAI/bge-m3")
        self.assertEqual(config.batch_size, DEFAULT_BATCH_SIZE)
        self.assertEqual(config.device, "auto")
        self.assertTrue(config.normalize_embeddings)

    def test_rejects_invalid_configuration(self):
        for config in (
            {"model_name": " "},
            {"batch_size": 0},
            {"device": "cuda"},
        ):
            with self.subTest(config=config):
                with self.assertRaises(ValueError):
                    EmbeddingConfig(**config)


class EmbedChunksTests(unittest.TestCase):
    def test_batches_documents_and_preserves_one_vector_per_chunk(self):
        chunks = [Document(page_content=f"chunk {index}") for index in range(7)]
        model = FakeEmbeddings()
        vectors = embed_chunks(chunks, model, batch_size=3)
        self.assertEqual(len(vectors), len(chunks))
        self.assertEqual([len(batch) for batch in model.batches], [3, 3, 1])
        self.assertTrue(all(len(vector) == 3 for vector in vectors))

    def test_batches_all_995_corpus_chunks_with_consistent_output(self):
        chunks = [Document(page_content=f"Nepali तथा English text {index}") for index in range(995)]
        model = FakeEmbeddings()
        vectors = embed_chunks(chunks, model, batch_size=DEFAULT_BATCH_SIZE)
        self.assertEqual(len(vectors), 995)
        self.assertEqual(len(model.batches), 125)
        self.assertEqual(len(model.batches[-1]), 3)
        self.assertEqual({len(vector) for vector in vectors}, {3})

    def test_empty_input_returns_no_vectors(self):
        self.assertEqual(embed_chunks([], FakeEmbeddings()), [])

    def test_rejects_empty_chunk_text(self):
        with self.assertRaisesRegex(ValueError, "non-empty"):
            embed_chunks([Document(page_content=" ")], FakeEmbeddings())

    def test_detects_embedding_count_mismatch(self):
        model = FakeEmbeddings(output=lambda count: [])
        with self.assertRaisesRegex(RuntimeError, "count mismatch"):
            embed_chunks([Document(page_content="text")], model)

    def test_detects_inconsistent_dimensions(self):
        model = FakeEmbeddings(output=lambda count: [[1.0, 2.0], [1.0]])
        chunks = [Document(page_content="one"), Document(page_content="two")]
        with self.assertRaisesRegex(RuntimeError, "dimensions are inconsistent"):
            embed_chunks(chunks, model, batch_size=2)

    def test_detects_non_finite_values(self):
        model = FakeEmbeddings(output=lambda count: [[float("nan")]])
        with self.assertRaisesRegex(RuntimeError, "non-finite"):
            embed_chunks([Document(page_content="text")], model)


if __name__ == "__main__":
    unittest.main()
