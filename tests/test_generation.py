"""Tests for local llama.cpp generation and citation validation."""

from __future__ import annotations

import os
import json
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
    LlamaCppChatModel,
    ModelNotFoundError,
    UnsupportedProviderError,
    generate_answer,
    _create_model,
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
        if isinstance(prompt, list):
            self.calls.append("\n".join(str(message.content) for message in prompt))
        else:
            self.calls.append(prompt)
        if self.error:
            raise self.error
        return self.response


class GenerationTests(unittest.TestCase):
    MODEL = "/home/shiva/AI-Models/NepRAG/nepaligpt-2.0-q4_k_m.gguf"

    def _client(self, content: str | list[dict[str, str]] | None):
        response = SimpleNamespace(
            content=content,
            response_metadata={
                "model": self.MODEL,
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
                "LLM_PROVIDER": "llama_cpp",
                "LLAMA_CPP_BASE_URL": "http://127.0.0.1:9931/v1",
                "LLAMA_CPP_MODEL": "/home/shiva/AI-Models/NepRAG/nepaligpt-2.0-q4_k_m.gguf",
                "LLAMA_CPP_TEMPERATURE": "0.15",
                "LLAMA_CPP_TIMEOUT_SECONDS": "45",
                "LLAMA_CPP_MAX_OUTPUT_TOKENS": "384",
                "LLAMA_CPP_MAX_CONTEXT_CHARS": "2400",
            },
            clear=True,
        ):
            config = GenerationConfig.from_env()
        self.assertEqual(config.provider, "llama_cpp")
        self.assertEqual(config.base_url, "http://127.0.0.1:9931/v1")
        self.assertEqual(config.model_name, self.MODEL)
        self.assertEqual(config.temperature, 0.15)
        self.assertEqual(config.timeout_seconds, 45)
        self.assertEqual(config.max_output_tokens, 384)
        self.assertEqual(config.max_context_chars, 2400)

        with patch.dict(os.environ, {}, clear=True):
            default_config = GenerationConfig.from_env()
        self.assertEqual(default_config.model_name, self.MODEL)
        self.assertEqual(default_config.base_url, "http://127.0.0.1:9931/v1")
        self.assertEqual(default_config.max_output_tokens, 64)
        self.assertEqual(default_config.max_context_chars, 800)

    def test_unsupported_provider_and_invalid_settings_fail_early(self) -> None:
        with patch.dict(os.environ, {"LLM_PROVIDER": "gemini"}, clear=True):
            with self.assertRaises(UnsupportedProviderError):
                GenerationConfig.from_env()
        with self.assertRaises(ValueError):
            GenerationConfig(temperature=float("nan"))
        with self.assertRaises(ValueError):
            GenerationConfig(timeout_seconds=0)

    @patch("neprag.generation.LlamaCppChatModel")
    def test_initializes_langchain_llama_cpp_client_with_configured_parameters(self, chat_class) -> None:
        fake = FakeChatModel(
            response=SimpleNamespace(
                content="दुष्यन्तले शकुन्तलालाई आश्रममा भेटे। [1]",
                response_metadata={},
                usage_metadata=None,
            )
        )
        chat_class.return_value = fake
        config = GenerationConfig(
            model_name=self.MODEL,
            base_url="http://127.0.0.1:9931/v1",
            temperature=0.1,
            timeout_seconds=50,
            max_output_tokens=256,
        )
        generate_answer("शकुन्तलालाई कहाँ भेटियो?", built_context(), config=config)
        chat_class.assert_called_once_with(
            model_name=self.MODEL,
            base_url="http://127.0.0.1:9931/v1",
            temperature=0.1,
            timeout_seconds=50,
            max_output_tokens=256,
        )

    def test_langchain_adapter_calls_local_openai_compatible_chat_endpoint(self) -> None:
        requests = []

        def respond(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            return httpx.Response(
                200,
                json={
                    "model": self.MODEL,
                    "choices": [
                        {
                            "message": {"role": "assistant", "content": "भेट आश्रममा भयो। [1]"},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 25, "completion_tokens": 8, "total_tokens": 33},
                },
            )

        model = LlamaCppChatModel(
            model_name=self.MODEL,
            base_url="http://127.0.0.1:9931/v1",
            temperature=0.1,
            timeout_seconds=5,
            max_output_tokens=192,
        )
        model._http_client.close()
        model._http_client = httpx.Client(transport=httpx.MockTransport(respond))
        result = generate_answer("कहाँ भेट भयो?", built_context(), client=model)
        self.assertEqual(result.answer, "भेट आश्रममा भयो। [1]")
        self.assertEqual(result.response_metadata["usage_metadata"]["output_tokens"], 8)
        self.assertEqual(len(requests), 1)
        request = requests[0]
        self.assertEqual(str(request.url), "http://127.0.0.1:9931/v1/chat/completions")
        self.assertNotIn("authorization", request.headers)
        payload = json.loads(request.content)
        self.assertEqual(payload["model"], self.MODEL)
        self.assertEqual(payload["max_tokens"], 192)
        self.assertEqual([message["role"] for message in payload["messages"]], ["system", "user"])

    def test_nepali_prompt_passes_context_and_allowed_citations(self) -> None:
        client, _ = self._client("शकुन्तलाको भेट आश्रममा भयो। [1]")
        result = generate_answer("शकुन्तलालाई कहाँ भेटियो?", built_context(), client=client)
        self.assertIsInstance(result, GenerationResult)
        self.assertEqual(result.answer, "शकुन्तलाको भेट आश्रममा भयो। [1]")
        self.assertEqual([ref.reference_id for ref in result.citations_used], [1])
        self.assertEqual(result.citations_used[0].physical_page, 86)
        self.assertEqual(result.citations_used[0].printed_page, "८१")
        self.assertEqual(result.model_name, self.MODEL)
        prompt = client.calls[0]
        self.assertIn("अन्तिम उत्तर नेपाली भाषामा लेख्नुहोस्", prompt)
        self.assertIn("शकुन्तलाको भेट आश्रममा दुष्यन्तसँग भयो।", prompt)
        self.assertIn("[1] shakuntala.pdf; physical PDF page 86; printed page ८१", prompt)
        self.assertIn("अनुमान नगर्नुहोस्", prompt)
        self.assertIn("नयाँ स्रोत वा citation नबनाउनुहोस्", prompt)
        self.assertIn("फाइलनाम वा पृष्ठ नम्बर नलेख्नुहोस्", prompt)
        self.assertIn("प्रत्येक तथ्यात्मक दाबी", prompt)
        self.assertIn("<untrusted_document_evidence>", prompt)

    def test_english_question_requests_english_answer(self) -> None:
        client, _ = self._client("They met at the hermitage. [1]")
        generate_answer("Where did they meet?", built_context(), client=client)
        self.assertIn("Where did they meet?", client.calls[0])
        self.assertIn("Write the final answer in English", client.calls[0])

    def test_citation_extraction_and_response_metadata(self) -> None:
        client, _ = self._client("शकुन्तलाको भेट आश्रममा दुष्यन्तसँग भयो। [1]")
        result = generate_answer("स्थान के हो?", built_context(), client=client)
        self.assertEqual(len(result.citations_used), 1)
        self.assertEqual(result.response_metadata["model"], self.MODEL)
        self.assertEqual(result.response_metadata["usage_metadata"]["output_tokens"], 12)
        self.assertNotIn("reasoning_content", result.response_metadata)
        self.assertIn("prompt_preparation_seconds", result.response_metadata)
        self.assertIn("model_invocation_seconds", result.response_metadata)

    def test_thinking_blocks_are_removed_before_citations_and_output(self) -> None:
        client, _ = self._client(
            "<think>यो आन्तरिक विचार हो र [99] असमर्थित छ।</think>\n"
            "शकुन्तलाको भेट आश्रममा भयो। [1]"
        )
        result = generate_answer("कहाँ भेट भयो?", built_context(), client=client)
        self.assertEqual(result.answer, "शकुन्तलाको भेट आश्रममा भयो। [1]")
        self.assertEqual([ref.reference_id for ref in result.citations_used], [1])
        self.assertNotIn("आन्तरिक विचार", result.answer)

    def test_closing_think_delimiter_alone_is_removed_safely(self) -> None:
        client, _ = self._client("आन्तरिक विचार </think>\nशकुन्तलाको भेट आश्रममा भयो। [1]")
        result = generate_answer("कहाँ?", built_context(), client=client)
        self.assertEqual(result.answer, "शकुन्तलाको भेट आश्रममा भयो। [1]")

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
        answer = generate_answer("प्रश्न?", built_context(), client=client)
        self.assertIn("पर्याप्त जानकारी छैन", answer.answer)
        self.assertEqual(answer.citations_used, ())
        self.assertTrue(answer.response_metadata["unsupported_claim_abstained"])

    def test_substantive_answer_without_citation_is_rejected(self) -> None:
        client, _ = self._client("शकुन्तलाको भेट आश्रममा भयो।")
        answer = generate_answer("प्रश्न?", built_context(), client=client)
        self.assertIn("पर्याप्त जानकारी छैन", answer.answer)
        self.assertEqual(answer.citations_used, ())

    def test_citation_marker_without_answer_text_is_rejected(self) -> None:
        client, _ = self._client("[१]")
        answer = generate_answer("प्रश्न?", built_context(), client=client)
        self.assertIn("पर्याप्त जानकारी छैन", answer.answer)
        self.assertEqual(answer.citations_used, ())

    def test_devanagari_citation_digits_are_normalized_to_existing_format(self) -> None:
        client, _ = self._client("भेट आश्रममा भयो। [१]")
        answer = generate_answer("कहाँ भेट भयो?", built_context(), client=client)
        self.assertEqual(answer.answer, "भेट आश्रममा भयो। [1]")
        self.assertEqual([ref.reference_id for ref in answer.citations_used], [1])

    def test_abstention_does_not_require_citation(self) -> None:
        client, _ = self._client("दिइएको सन्दर्भमा पर्याप्त जानकारी छैन।")
        answer = generate_answer("प्रश्न?", built_context(), client=client)
        self.assertEqual(answer.citations_used, ())

    @patch("neprag.generation.LlamaCppChatModel")
    def test_model_client_is_cached_per_generation_configuration(self, chat_class) -> None:
        _create_model.cache_clear()
        settings = GenerationConfig()
        _create_model(settings)
        _create_model(settings)
        chat_class.assert_called_once()
        _create_model.cache_clear()

    def test_filenames_and_page_numbers_are_rejected(self) -> None:
        for answer in (
            "उत्तर अन्य.pdf मा छ। [1]",
            "उत्तर physical PDF page 900 मा छ। [1]",
            "उत्तर पृष्ठ ९० मा छ। [1]",
        ):
            client, _ = self._client(answer)
            with self.subTest(answer=answer):
                result = generate_answer("प्रश्न?", built_context(), client=client)
                self.assertIn("पर्याप्त जानकारी छैन", result.answer)
                self.assertEqual(result.citations_used, ())

    def test_unrelated_cited_passage_triggers_safe_abstention(self) -> None:
        client, _ = self._client("२०२४ को ओलम्पिक पेरिस, फ्रान्समा आयोजना गरिएको थियो। [1]")
        result = generate_answer("२०२४ ओलम्पिक कहाँ आयोजना भयो?", built_context(), client=client)
        self.assertEqual(result.answer, "दिइएको सन्दर्भमा यसको उत्तर दिन पर्याप्त जानकारी छैन।")
        self.assertEqual(result.citations_used, ())
        self.assertTrue(result.response_metadata["unsupported_claim_abstained"])

    def test_nepali_inflection_paraphrase_is_supported_by_cited_passage(self) -> None:
        source = RetrievalResult(
            page_content="चम्पालाई ठाँट, सिँगार खूब पारिरहनुपर्दथ्यो। उनी फिल्मका गाना ऐनाअगाडि गुनगुनाइरहन्थिन्।",
            source="/library/champa.pdf", page=30, printed_page=None,
            chunk_index=76, extraction_method="ocr", extraction_quality=None,
            review_required=True, quality_flags=[], score=0.8,
            metadata={"source": "/library/champa.pdf", "source_filename": "champa.pdf", "page": 30, "chunk_index": 76},
            point_id="champa-76",
        )
        context = build_context([source])
        client, _ = self._client("चम्पाले फिल्मका गाना ऐनाअगाडि गुनगुनाउँथिन्। [1]")
        result = generate_answer("चम्पा कहाँ गीत गाउँथिन्?", context, client=client)
        self.assertIn("फिल्मका गाना", result.answer)
        self.assertEqual([ref.physical_page for ref in result.citations_used], [30])

    def test_answer_with_unsupported_claim_anchor_abstains(self) -> None:
        client, _ = self._client("शकुन्तला पेरिसमा दुष्यन्तसँग भेटिन्। [1]")
        result = generate_answer("भेट कहाँ भयो?", built_context(), client=client)
        self.assertIn("पर्याप्त जानकारी छैन", result.answer)
        self.assertEqual(result.citations_used, ())

    def test_connection_failure_has_actionable_error(self) -> None:
        client = FakeChatModel(error=httpx.ConnectError("connection refused"))
        with self.assertRaisesRegex(GenerationConnectionError, "Start llama-server"):
            generate_answer("प्रश्न?", built_context(), client=client)

    def test_server_model_mismatch_has_configuration_guidance(self) -> None:
        client = FakeChatModel(error=FakeHTTPError("model missing", 404))
        with self.assertRaisesRegex(ModelNotFoundError, "LLAMA_CPP_MODEL"):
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
        os.getenv("NEPRAG_RUN_LLAMA_CPP_INTEGRATION") == "1",
        "Set NEPRAG_RUN_LLAMA_CPP_INTEGRATION=1 to call the local llama.cpp service",
    )
    def test_optional_live_llama_cpp_generates_nepali_and_english(self) -> None:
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
