"""Offline tests for Ollama generation and citation validation."""

from __future__ import annotations

import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import httpx

from neprag.context_builder import BuiltContext, build_context
from neprag.generation import (
    GenerationConfig,
    GenerationConnectionError,
    GenerationRequestError,
    GenerationResult,
    GenerationTimeoutError,
    InvalidResponseError,
    ModelNotFoundError,
    UnsupportedProviderError,
    generate_answer,
)
from neprag.retrieval import RetrievalResult


def built_context() -> BuiltContext:
    result = RetrievalResult(
        page_content="शकुन्तलाको भेट आश्रममा दुष्यन्तसँग भयो।",
        source="/library/shakuntala.pdf",
        page=86,
        printed_page="८१",
        chunk_index=120,
        extraction_method="ocr",
        extraction_quality="ocr_needs_review",
        review_required=True,
        quality_flags=["ocr_used"],
        score=0.58,
        metadata={
            "source": "/library/shakuntala.pdf",
            "source_filename": "shakuntala.pdf",
            "page": 86,
            "printed_page": "८१",
            "chunk_index": 120,
        },
        point_id="point-120",
    )
    return build_context([result])


class FakeHTTPError(Exception):
    def __init__(self, message: str, status_code: int):
        super().__init__(message)
        self.status_code = status_code


class FakeChatModel:
    def __init__(self, response=None, error: Exception | None = None):
        self.response = response
        self.error = error
        self.calls: list[str] = []

    def invoke(self, prompt: str):
        self.calls.append(prompt)
        if self.error:
            raise self.error
        return self.response


class GenerationTests(unittest.TestCase):
    def _client(self, content: str | list[dict[str, str]] | None):
        response = SimpleNamespace(
            content=content,
            response_metadata={
                "model": "qwen3:4b",
                "done": True,
                "eval_count": 12,
            },
            usage_metadata={"input_tokens": 30, "output_tokens": 12},
            additional_kwargs={"reasoning_content": "must not be returned"},
        )
        model = FakeChatModel(response=response)
        return model, model

    def test_defaults_and_environment_configuration(self) -> None:
        with patch.dict(
            os.environ,
            {
                "LLM_PROVIDER": "ollama",
                "OLLAMA_BASE_URL": "http://127.0.0.1:11434",
                "OLLAMA_MODEL": "qwen3:4b",
                "OLLAMA_TEMPERATURE": "0.15",
                "OLLAMA_TIMEOUT_SECONDS": "45",
            },
            clear=True,
        ):
            config = GenerationConfig.from_env()
        self.assertEqual(config.provider, "ollama")
        self.assertEqual(config.base_url, "http://127.0.0.1:11434")
        self.assertEqual(config.model_name, "qwen3:4b")
        self.assertEqual(config.temperature, 0.15)
        self.assertEqual(config.timeout_seconds, 45)
        self.assertFalse(config.reasoning)

        with patch.dict(os.environ, {}, clear=True):
            default_config = GenerationConfig.from_env()
        self.assertEqual(default_config.model_name, "qwen3:4b")
        self.assertEqual(default_config.base_url, "http://localhost:11434")

    def test_unsupported_provider_and_invalid_settings_fail_early(self) -> None:
        with patch.dict(os.environ, {"LLM_PROVIDER": "gemini"}, clear=True):
            with self.assertRaises(UnsupportedProviderError):
                GenerationConfig.from_env()
        with self.assertRaises(ValueError):
            GenerationConfig(temperature=float("nan"))
        with self.assertRaises(ValueError):
            GenerationConfig(timeout_seconds=0)

    @patch("neprag.generation.ChatOllama")
    def test_initializes_chatollama_with_configured_supported_parameters(self, chat_class) -> None:
        fake = FakeChatModel(
            response=SimpleNamespace(
                content="दुष्यन्तले शकुन्तलालाई आश्रममा भेटे। [1]",
                response_metadata={},
                usage_metadata=None,
            )
        )
        chat_class.return_value = fake
        config = GenerationConfig(
            model_name="qwen3:4b",
            base_url="http://localhost:11434",
            temperature=0.1,
            timeout_seconds=50,
        )
        generate_answer("शकुन्तलालाई कहाँ भेटियो?", built_context(), config=config)
        chat_class.assert_called_once_with(
            model="qwen3:4b",
            base_url="http://localhost:11434",
            temperature=0.1,
            reasoning=False,
            validate_model_on_init=True,
            client_kwargs={"timeout": 50},
        )

    def test_nepali_prompt_passes_context_and_allowed_citations(self) -> None:
        client, _ = self._client("शकुन्तलाको भेट आश्रममा भयो। [1]")
        result = generate_answer("शकुन्तलालाई कहाँ भेटियो?", built_context(), client=client)
        self.assertIsInstance(result, GenerationResult)
        self.assertEqual(result.answer, "शकुन्तलाको भेट आश्रममा भयो। [1]")
        self.assertEqual([ref.reference_id for ref in result.citations_used], [1])
        self.assertEqual(result.citations_used[0].physical_page, 86)
        self.assertEqual(result.citations_used[0].printed_page, "८१")
        self.assertEqual(result.model_name, "qwen3:4b")
        prompt = client.calls[0]
        self.assertIn("अन्तिम उत्तर नेपाली भाषामा लेख्नुहोस्", prompt)
        self.assertIn("शकुन्तलाको भेट आश्रममा दुष्यन्तसँग भयो।", prompt)
        self.assertIn("[1] shakuntala.pdf; physical PDF page 86; printed page ८१", prompt)
        self.assertIn("अनुमान नगर्नुहोस्", prompt)
        self.assertIn("नयाँ स्रोत वा citation नबनाउनुहोस्", prompt)
        self.assertIn("फाइलनाम वा पृष्ठ नम्बर नलेख्नुहोस्", prompt)

    def test_english_question_requests_english_answer(self) -> None:
        client, _ = self._client("They met at the hermitage. [1]")
        generate_answer("Where did they meet?", built_context(), client=client)
        self.assertIn("Where did they meet?", client.calls[0])
        self.assertIn("Write the final answer in English", client.calls[0])

    def test_citation_extraction_and_response_metadata(self) -> None:
        client, _ = self._client("दुवै अंशले भेटको स्थान आश्रम भएको देखाउँछन्। [1]")
        result = generate_answer("स्थान के हो?", built_context(), client=client)
        self.assertEqual(len(result.citations_used), 1)
        self.assertEqual(result.response_metadata["model"], "qwen3:4b")
        self.assertEqual(result.response_metadata["usage_metadata"]["output_tokens"], 12)
        self.assertNotIn("reasoning_content", result.response_metadata)

    def test_thinking_blocks_are_removed_before_citations_and_output(self) -> None:
        client, _ = self._client(
            "<think>यो आन्तरिक विचार हो र [99] असमर्थित छ।</think>\n"
            "सन्दर्भअनुसार भेट आश्रममा भयो। [1]"
        )
        result = generate_answer("कहाँ भेट भयो?", built_context(), client=client)
        self.assertEqual(result.answer, "सन्दर्भअनुसार भेट आश्रममा भयो। [1]")
        self.assertEqual([ref.reference_id for ref in result.citations_used], [1])
        self.assertNotIn("आन्तरिक विचार", result.answer)

    def test_closing_think_delimiter_alone_is_removed_safely(self) -> None:
        client, _ = self._client("आन्तरिक विचार </think>\nउत्तर आश्रममा भयो। [1]")
        result = generate_answer("कहाँ?", built_context(), client=client)
        self.assertEqual(result.answer, "उत्तर आश्रममा भयो। [1]")

    def test_text_content_blocks_are_supported(self) -> None:
        client, _ = self._client(
            [{"type": "text", "text": "भेट आश्रममा भयो। [1]"}]
        )
        result = generate_answer("कहाँ?", built_context(), client=client)
        self.assertIn("भेट आश्रममा भयो", result.answer)

    def test_empty_context_fallback_matches_question_language(self) -> None:
        client, _ = self._client("unused")
        empty = BuiltContext("", (), 0, 0, 100)
        english = generate_answer("What happened?", empty, client=client)
        nepali = generate_answer("के भयो?", empty, client=client)
        self.assertIn("does not contain enough information", english.answer)
        self.assertIn("पर्याप्त जानकारी छैन", nepali.answer)
        self.assertEqual(english.citations_used, ())
        self.assertTrue(english.response_metadata["empty_context"])
        self.assertEqual(client.calls, [])

    def test_unknown_citation_is_rejected(self) -> None:
        client, _ = self._client("दाबी [99]")
        with self.assertRaisesRegex(InvalidResponseError, "not present"):
            generate_answer("प्रश्न?", built_context(), client=client)

    def test_filenames_and_page_numbers_are_rejected(self) -> None:
        for answer in (
            "उत्तर अन्य.pdf मा छ। [1]",
            "उत्तर physical PDF page 900 मा छ। [1]",
        ):
            client, _ = self._client(answer)
            with self.subTest(answer=answer), self.assertRaisesRegex(
                InvalidResponseError, "filename or page number"
            ):
                generate_answer("प्रश्न?", built_context(), client=client)

    def test_connection_failure_has_actionable_error(self) -> None:
        client = FakeChatModel(error=httpx.ConnectError("connection refused"))
        with self.assertRaisesRegex(GenerationConnectionError, "Start the Ollama app"):
            generate_answer("प्रश्न?", built_context(), client=client)

    def test_missing_model_has_pull_command(self) -> None:
        client = FakeChatModel(error=FakeHTTPError("model qwen3:4b not found", 404))
        with self.assertRaisesRegex(ModelNotFoundError, "ollama pull qwen3:4b"):
            generate_answer("प्रश्न?", built_context(), client=client)

    def test_timeout_and_generic_generation_errors_are_wrapped(self) -> None:
        with self.assertRaises(GenerationTimeoutError):
            generate_answer(
                "प्रश्न?", built_context(), client=FakeChatModel(error=httpx.ReadTimeout("timed out"))
            )
        with self.assertRaises(GenerationRequestError) as raised:
            generate_answer(
                "प्रश्न?",
                built_context(),
                client=FakeChatModel(error=RuntimeError("private internal detail")),
            )
        self.assertNotIn("private internal detail", str(raised.exception))

    def test_empty_or_malformed_responses_are_rejected(self) -> None:
        for response in (
            None,
            SimpleNamespace(content="  "),
            SimpleNamespace(content="<think>unfinished reasoning"),
        ):
            client = FakeChatModel(response=response)
            with self.subTest(response=response), self.assertRaises(InvalidResponseError):
                generate_answer("प्रश्न?", built_context(), client=client)

    @unittest.skipUnless(
        os.getenv("NEPRAG_RUN_OLLAMA_INTEGRATION") == "1",
        "Set NEPRAG_RUN_OLLAMA_INTEGRATION=1 to call the local Ollama service",
    )
    def test_optional_live_ollama_generates_nepali_and_english(self) -> None:
        context = built_context()
        nepali = generate_answer("शकुन्तलालाई कहाँ भेटियो?", context)
        english = generate_answer("Where did Shakuntala meet Dushyanta?", context)

        self.assertTrue(any("\u0900" <= character <= "\u097f" for character in nepali.answer))
        self.assertTrue(any(character.isascii() and character.isalpha() for character in english.answer))
        self.assertEqual([ref.reference_id for ref in nepali.citations_used], [1])
        self.assertEqual([ref.reference_id for ref in english.citations_used], [1])
        self.assertNotRegex(nepali.answer + english.answer, r"</?think>")

    def test_malformed_response_metadata_is_rejected(self) -> None:
        response = SimpleNamespace(content="उत्तर [1]", response_metadata=object())
        with self.assertRaisesRegex(InvalidResponseError, "malformed response metadata"):
            generate_answer("प्रश्न?", built_context(), client=FakeChatModel(response=response))


if __name__ == "__main__":
    unittest.main()
