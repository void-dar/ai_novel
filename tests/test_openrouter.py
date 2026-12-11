import asyncio
import json
import os
import ssl
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime
from pathlib import Path
import subprocess
import sys
import unittest
from typing import Any

import httpx

from ai_novel.config import Settings
from ai_novel.llm.openrouter import (
    AuthenticationError,
    ConfigurationError,
    ClientRequestError,
    OpenRouterTransport,
    ModelDeniedError,
    NoCreditsError,
    ProviderServerError,
    RateLimitError,
    ResponseError,
    ServiceUnavailableError,
    TransportError,
    _cost,
    _retry_after_seconds,
)


def settings(api_key: str | None = "test-secret") -> Settings:
    return Settings(
        DATABASE_URL="postgresql+asyncpg://user:pass@localhost/db",
        OPENROUTER_API_KEY=api_key,
    )


def completion_response(**overrides: Any) -> httpx.Response:
    body = {
        "id": "req_123-safe",
        "model": "upstream-model",
        "choices": [
            {
                "message": {"role": "assistant", "content": "hello"},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
    }
    body.update(overrides)
    return httpx.Response(200, json=body)


class OpenRouterTransportTests(unittest.IsolatedAsyncioTestCase):
    def test_cost_accepts_only_finite_non_negative_numbers(self):
        self.assertEqual(_cost(0.000123), 0.000123)
        self.assertEqual(_cost(0), 0.0)
        self.assertIsNone(_cost(-0.1))
        self.assertIsNone(_cost(True))
        self.assertIsNone(_cost(float("inf")))
        self.assertIsNone(_cost(float("nan")))
        self.assertIsNone(_cost("0.01"))
        self.assertIsNone(_cost(None))

    def test_retry_after_rejects_nonfinite_and_unbounded_seconds(self):
        for value in ("Infinity", "NaN", "1e999", "1e100", "86401"):
            with self.subTest(value=value):
                self.assertIsNone(_retry_after_seconds(value))

        self.assertEqual(_retry_after_seconds("86400"), 86400)

    def test_retry_after_keeps_http_dates_and_bounds_their_wait_metadata(self):
        retry_at = datetime.now(timezone.utc) + timedelta(seconds=60)
        seconds = _retry_after_seconds(format_datetime(retry_at, usegmt=True))
        self.assertIsNotNone(seconds)
        self.assertGreaterEqual(seconds, 0)
        self.assertLessEqual(seconds, 60)

        far_future = format_datetime(
            datetime.now(timezone.utc) + timedelta(days=2), usegmt=True
        )
        self.assertIsNone(_retry_after_seconds(far_future))

    def test_import_does_not_attempt_network_access(self):
        project_root = Path(__file__).parents[2]
        environment = os.environ.copy()
        environment["PYTHONPATH"] = str(project_root)
        script = (
            "import socket; "
            "socket.socket.connect = lambda *args, **kwargs: "
            "(_ for _ in ()).throw(AssertionError('network access during import')); "
            "import ai_novel.llm.openrouter"
        )

        result = subprocess.run(
            [sys.executable, "-c", script],
            cwd=project_root / "ai_novel",
            env=environment,
            capture_output=True,
            text=True,
            timeout=15,
        )

        self.assertEqual(result.returncode, 0, result.stderr)

    async def test_posts_chat_completion_using_role_model_and_safe_metadata(self):
        captured = {}

        def respond(request):
            captured["url"] = str(request.url)
            captured["headers"] = request.headers
            captured["payload"] = json.loads(request.content)
            return completion_response()

        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            transport = OpenRouterTransport(settings(), client)
            result = await transport.complete(
                "brain", system_prompt="system", user_prompt="user", max_tokens=77
            )

        self.assertEqual(captured["url"], "https://openrouter.ai/api/v1/chat/completions")
        self.assertIn(
            "Authorization", captured["headers"], "authorization header was not sent"
        )
        self.assertTrue(
            captured["headers"]["Authorization"].startswith("Bearer "),
            "authorization header must use bearer authentication",
        )
        self.assertEqual(
            captured["payload"],
            {
                "model": "deepseek/deepseek-v4.1-flash-1017",
                "reasoning": {"enabled": False},
                "messages": [
                    {"role": "system", "content": "system"},
                    {"role": "user", "content": "user"},
                ],
                "max_tokens": 77,
                "temperature": 0.6,
                "provider": {"sort": "price", "allow_fallbacks": True, "require_parameters": True},
                "response_format": {"type": "json_object"},
            },
        )
        self.assertEqual(result.text, "hello")
        self.assertEqual(result.metadata.model, "deepseek/deepseek-v4.1-flash-1017")
        self.assertEqual(result.metadata.request_id, "req_123-safe")
        self.assertEqual(result.metadata.prompt_tokens, 3)
        self.assertEqual(result.metadata.completion_tokens, 2)
        self.assertEqual(result.metadata.total_tokens, 5)
        self.assertEqual(result.metadata.finish_reason, "stop")

    async def test_analysis_role_uses_analysis_model_and_default_output_limit(self):
        captured = {}

        def respond(request):
            captured.update(json.loads(request.content))
            return completion_response()

        configured = Settings(
            DATABASE_URL="postgresql+asyncpg://user:pass@localhost/db",
            OPENROUTER_API_KEY="test-secret",
            OPENROUTER_ANALYSIS_MODEL="thedrummer/unslopnemo-12b",
            OPENROUTER_SECTION_MAX_OUTPUT_TOKENS=91,
        )
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            await OpenRouterTransport(configured, client).complete(
                "analysis", system_prompt="s", user_prompt="u"
            )

        self.assertEqual(captured["model"], "thedrummer/unslopnemo-12b")
        self.assertNotIn("response_format", captured)
        self.assertEqual(captured["max_tokens"], 91)

    async def test_reranker_role_uses_configured_model_and_output_limit(self):
        captured = {}

        def respond(request):
            captured.update(json.loads(request.content))
            return completion_response()

        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            await OpenRouterTransport(settings(), client).complete(
                "reranker", system_prompt="s", user_prompt="u", max_tokens=256
            )

        self.assertEqual(captured["model"], "deepseek/deepseek-v4.1-flash-1017")
        self.assertEqual(captured["max_tokens"], 256)

    async def test_role_output_caps_allow_the_exact_model_limit(self):
        captured = []

        def respond(request):
            captured.append(json.loads(request.content)["max_tokens"])
            return completion_response()

        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            transport = OpenRouterTransport(settings(), client)
            await transport.complete(
                "writer", system_prompt="s", user_prompt="u", max_tokens=24000
            )
            await transport.complete(
                "analysis", system_prompt="s", user_prompt="u", max_tokens=16384
            )
            await transport.complete(
                "brain", system_prompt="s", user_prompt="u", max_tokens=131072
            )
            await transport.complete(
                "reranker", system_prompt="s", user_prompt="u", max_tokens=8192
            )

        self.assertEqual(captured, [24000, 16384, 131072, 8192])

    async def test_role_output_caps_reject_values_above_model_limit_without_request(self):
        def fail_if_called(request):
            raise AssertionError("over-limit output tokens must not send a request")

        async with httpx.AsyncClient(transport=httpx.MockTransport(fail_if_called)) as client:
            transport = OpenRouterTransport(settings(), client)
            over_limits = (
                ("writer", 24001),
                ("analysis", 16385),
                ("brain", 131073),
                ("reranker", 8193),
            )
            for role, token_limit in over_limits:
                with self.subTest(role=role):
                    with self.assertRaises(ValueError):
                        await transport.complete(
                            role,
                            system_prompt="s",
                            user_prompt="u",
                            max_tokens=token_limit,
                        )

    def test_section_output_setting_upper_bound_remains_28000(self):
        with self.assertRaises(ValueError):
            Settings(
                DATABASE_URL="postgresql+asyncpg://user:pass@localhost/db",
                OPENROUTER_SECTION_MAX_OUTPUT_TOKENS=28001,
            )

    async def test_missing_or_blank_key_is_rejected_without_echoing_key(self):
        for key in (None, "   "):
            with self.subTest(key=key):
                async with httpx.AsyncClient() as client:
                    with self.assertRaises(ConfigurationError) as raised:
                        OpenRouterTransport(settings(key), client)
                self.assertEqual(
                    str(raised.exception), "OpenRouter API key is not configured"
                )

    async def test_auth_error_does_not_expose_upstream_body(self):
        secret_body = "provider details and test-secret"

        async def respond(request):
            return httpx.Response(401, text=secret_body)

        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            transport = OpenRouterTransport(settings(), client)
            with self.assertRaises(AuthenticationError) as raised:
                await transport.complete("writer", system_prompt="s", user_prompt="u")

        self.assertEqual(str(raised.exception), "OpenRouter rejected the request")

    async def test_nonretryable_provider_rejections_have_typed_safe_errors(self):
        cases = (
            (400, ClientRequestError),
            (402, NoCreditsError),
            (403, ModelDeniedError),
        )
        for status, error_type in cases:
            with self.subTest(status=status):
                async def respond(request):
                    return httpx.Response(status, text="private provider details")

                async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
                    with self.assertRaises(error_type) as raised:
                        await OpenRouterTransport(settings(), client).complete(
                            "writer", system_prompt="s", user_prompt="u"
                        )

                self.assertFalse(raised.exception.retryable)
                self.assertNotIn("private provider details", str(raised.exception))

    async def test_rate_limit_is_retryable_and_parses_retry_after(self):
        async def respond(request):
            return httpx.Response(429, headers={"Retry-After": "12"}, text="private body")

        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            with self.assertRaises(RateLimitError) as raised:
                await OpenRouterTransport(settings(), client).complete(
                    "writer", system_prompt="s", user_prompt="u"
                )

        self.assertTrue(raised.exception.retryable)
        self.assertEqual(raised.exception.retry_after_seconds, 12)
        self.assertNotIn("private body", str(raised.exception))

    async def test_service_unavailable_is_retryable(self):
        async def respond(request):
            return httpx.Response(503, headers={"Retry-After": "5"}, text="private body")

        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            with self.assertRaises(ServiceUnavailableError) as raised:
                await OpenRouterTransport(settings(), client).complete(
                    "writer", system_prompt="s", user_prompt="u"
                )

        self.assertTrue(raised.exception.retryable)
        self.assertEqual(raised.exception.retry_after_seconds, 5)

    async def test_generic_server_failure_is_retryable_and_sanitized(self):
        async def respond(request):
            return httpx.Response(500, headers={"Retry-After": "7"}, text="private body")

        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            with self.assertRaises(ProviderServerError) as raised:
                await OpenRouterTransport(settings(), client).complete(
                    "writer", system_prompt="s", user_prompt="u"
                )

        self.assertTrue(raised.exception.retryable)
        self.assertEqual(raised.exception.retry_after_seconds, 7)
        self.assertNotIn("private body", str(raised.exception))

    async def test_400_unsupported_parameter_is_nonretryable_and_sanitized(self):
        async def respond(request):
            return httpx.Response(400, text="unsupported parameter: max_tokens")

        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            with self.assertRaises(ClientRequestError) as raised:
                await OpenRouterTransport(settings(), client).complete(
                    "writer", system_prompt="s", user_prompt="u"
                )

        self.assertFalse(raised.exception.retryable)
        self.assertNotIn("unsupported parameter", str(raised.exception))

    async def test_empty_or_whitespace_completion_is_malformed(self):
        for content in ("", " \n\t"):
            with self.subTest(content=content):
                async def respond(request):
                    return completion_response(
                        choices=[
                            {
                                "message": {"role": "assistant", "content": content},
                                "finish_reason": "stop",
                            }
                        ]
                    )

                async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
                    with self.assertRaises(ResponseError):
                        await OpenRouterTransport(settings(), client).complete(
                            "writer", system_prompt="s", user_prompt="u"
                        )

    async def test_cancellation_propagates(self):
        class CancellingClient:
            async def post(self, *args, **kwargs):
                raise asyncio.CancelledError

        with self.assertRaises(asyncio.CancelledError):
            await OpenRouterTransport(settings(), CancellingClient()).complete(
                "writer", system_prompt="s", user_prompt="u"
            )

    async def test_timeout_is_reported_as_ambiguous_without_exposing_request_data(self):
        async def respond(request):
            raise httpx.ReadTimeout("test-secret user prompt")

        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            with self.assertRaises(TransportError) as raised:
                await OpenRouterTransport(settings(), client).complete(
                    "writer", system_prompt="s", user_prompt="sensitive prompt"
                )

        self.assertTrue(raised.exception.remote_completion_possible)
        self.assertEqual(
            str(raised.exception),
            "OpenRouter request failed; remote completion may have occurred",
        )

    async def test_raw_ssl_error_is_reported_as_ambiguous(self):
        async def respond(request):
            raise ssl.SSLError("bad record mac")

        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            with self.assertRaises(TransportError) as raised:
                await OpenRouterTransport(settings(), client).complete(
                    "writer", system_prompt="s", user_prompt="u"
                )

        self.assertTrue(raised.exception.remote_completion_possible)

    async def test_rejects_unsupported_role_without_request(self):
        async def respond(request):
            self.fail("unsupported role must not send a request")

        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            with self.assertRaises(ValueError):
                await OpenRouterTransport(settings(), client).complete(
                    "unknown", system_prompt="s", user_prompt="u"
                )


if __name__ == "__main__":
    unittest.main()
