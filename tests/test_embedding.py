"""Tests for the application's LangChain Nepali embedding model."""

import unittest
from unittest.mock import patch

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from neprag.embedding import (
    DEFAULT_BATCH_SIZE,
    EMBEDDING_DIMENSION,
    EMBEDDING_MODEL,
    MAX_SEQUENCE_LENGTH,
    EmbeddingConfig,
    _select_device,
    embed_chunks,
    get_embedding_tokenizer,
    load_embedding_model,
)


class FakeEmbeddings(Embeddings):
    def __init__(self, dimension: int = EMBEDDING_DIMENSION, *, output=None):
        self.dimension = dimension
        self.output = output
        self.batches = []

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.batches.append(list(texts))
        if self.output is not None:
            return self.output(len(texts))
        return [[0.25] * self.dimension for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return [0.25] * self.dimension


class EmbeddingConfigTests(unittest.TestCase):
    def test_nepali_embedder_is_the_only_default_configuration(self):
        config = EmbeddingConfig()
        self.assertEqual(config.model_name, EMBEDDING_MODEL)
        self.assertEqual(config.batch_size, DEFAULT_BATCH_SIZE)
        self.assertEqual(config.device, "auto")
        self.assertTrue(config.normalize_embeddings)
        self.assertEqual(config.vector_size, EMBEDDING_DIMENSION)
        self.assertEqual(config.max_sequence_length, MAX_SEQUENCE_LENGTH)

    def test_rejects_invalid_configuration(self):
        for config in (
            {"batch_size": 0},
            {"device": "tpu"},
        ):
            with self.subTest(config=config):
                with self.assertRaises(ValueError):
                    EmbeddingConfig(**config)

    def test_batch_size_is_configurable_through_environment(self):
        with patch.dict("os.environ", {"NEPRAG_EMBEDDING_BATCH_SIZE": "4"}):
            self.assertEqual(EmbeddingConfig.from_env().batch_size, 4)
        with patch.dict("os.environ", {"NEPRAG_EMBEDDING_BATCH_SIZE": "invalid"}):
            with self.assertRaisesRegex(ValueError, "NEPRAG_EMBEDDING_BATCH_SIZE"):
                EmbeddingConfig.from_env()


class EmbedChunksTests(unittest.TestCase):
    def test_batches_documents_and_preserves_one_vector_per_chunk(self):
        chunks = [Document(page_content=f"chunk {index}") for index in range(7)]
        model = FakeEmbeddings()
        vectors = embed_chunks(chunks, model, batch_size=3)
        self.assertEqual(len(vectors), len(chunks))
        self.assertEqual([len(batch) for batch in model.batches], [3, 3, 1])
        self.assertTrue(all(len(vector) == EMBEDDING_DIMENSION for vector in vectors))

    def test_validates_configured_output_dimension(self):
        chunk = Document(page_content="chunk")
        with self.assertRaisesRegex(RuntimeError, "expected 768"):
            embed_chunks([chunk], FakeEmbeddings(dimension=3))

    def test_batches_all_995_corpus_chunks_with_consistent_output(self):
        chunks = [Document(page_content=f"Nepali तथा English text {index}") for index in range(995)]
        model = FakeEmbeddings()
        vectors = embed_chunks(chunks, model, batch_size=DEFAULT_BATCH_SIZE)
        self.assertEqual(len(vectors), 995)
        self.assertEqual(len(model.batches), 125)
        self.assertEqual(len(model.batches[-1]), 3)
        self.assertEqual({len(vector) for vector in vectors}, {EMBEDDING_DIMENSION})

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
        model = FakeEmbeddings(output=lambda count: [[float("nan")] * EMBEDDING_DIMENSION])
        with self.assertRaisesRegex(RuntimeError, "non-finite"):
            embed_chunks([Document(page_content="text")], model)

    def test_cuda_oom_reduces_batch_then_falls_back_to_cpu(self):
        class FakeCudaClient:
            device = "cuda:0"

            def __init__(self):
                self.moves = []

            def to(self, device):
                self.moves.append(device)
                self.device = device

        class OOMEmbeddings:
            def __init__(self):
                self.client = FakeCudaClient()
                self.attempted_sizes = []

            def embed_documents(self, texts):
                self.attempted_sizes.append(len(texts))
                if self.client.device.startswith("cuda"):
                    raise RuntimeError("CUDA out of memory")
                return [[0.25] * EMBEDDING_DIMENSION for _ in texts]

        chunks = [Document(page_content=f"chunk {index}") for index in range(3)]
        model = OOMEmbeddings()
        vectors = embed_chunks(chunks, model, batch_size=3)

        self.assertEqual(len(vectors), len(chunks))
        self.assertTrue(all(len(vector) == EMBEDDING_DIMENSION for vector in vectors))
        self.assertEqual(model.client.moves, ["cpu"])
        self.assertEqual(model.attempted_sizes, [3, 1, 1, 2])

    def test_cuda_selection_and_cpu_fallback(self):
        with patch("neprag.embedding.torch.cuda.is_available", return_value=True):
            self.assertEqual(_select_device("auto"), "cuda")
        with patch("neprag.embedding.torch.cuda.is_available", return_value=False):
            self.assertEqual(_select_device("auto"), "cpu")
            with self.assertRaisesRegex(RuntimeError, "CUDA was requested"):
                _select_device("cuda")
        with patch("neprag.embedding.torch.cuda.is_available", return_value=True):
            self.assertEqual(_select_device("cpu"), "cpu")

    def test_loader_applies_model_and_token_limit_without_downloading(self):
        class FakeClient:
            max_seq_length = None
            tokenizer = object()

        class FakeHuggingFaceEmbeddings:
            def __init__(self, **kwargs):
                self.kwargs = kwargs
                self.client = FakeClient()

        config = EmbeddingConfig()
        with (
            patch("neprag.embedding.HuggingFaceEmbeddings", FakeHuggingFaceEmbeddings),
            patch("neprag.embedding.torch.cuda.is_available", return_value=True),
        ):
            model = load_embedding_model(config)
        self.assertEqual(model.client.max_seq_length, MAX_SEQUENCE_LENGTH)
        self.assertEqual(model.kwargs["model_name"], EMBEDDING_MODEL)
        self.assertEqual(model.kwargs["model_kwargs"]["device"], "cuda")
        self.assertTrue(model.kwargs["encode_kwargs"]["normalize_embeddings"])
        self.assertIs(get_embedding_tokenizer(model), model.client.tokenizer)

    def test_loader_supports_current_langchain_private_client_attribute(self):
        class FakeClient:
            max_seq_length = None
            tokenizer = object()

        class FakeHuggingFaceEmbeddings:
            def __init__(self, **kwargs):
                self.kwargs = kwargs
                self._client = FakeClient()

        with (
            patch("neprag.embedding.HuggingFaceEmbeddings", FakeHuggingFaceEmbeddings),
            patch("neprag.embedding.torch.cuda.is_available", return_value=False),
        ):
            model = load_embedding_model(EmbeddingConfig())

        self.assertEqual(model._client.max_seq_length, MAX_SEQUENCE_LENGTH)
        self.assertEqual(model.kwargs["model_kwargs"]["device"], "cpu")
        self.assertIs(get_embedding_tokenizer(model), model._client.tokenizer)


if __name__ == "__main__":
    unittest.main()
