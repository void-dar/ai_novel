"""Mocked OpenRouter reranker behavior and safe fallback tests."""

import asyncio
import json
import unittest

import httpx

from ai_novel.config import Settings
from ai_novel.llm.openrouter import OpenRouterTransport
from ai_novel.services.generation.reranker import (
    MAX_RERANK_CANDIDATES,
    rerank_chunks,
)


class GenerationRerankerTests(unittest.IsolatedAsyncioTestCase):
    async def test_reranker_uses_configured_model_and_only_accepts_candidate_ids(self):
        captured = {}
        candidates = [
            {"id": 10, "text": "recent candidate", "chapter_number": 5},
            {"id": 20, "text": "topically relevant candidate", "chapter_number": 2},
        ]

        def respond(request):
            captured["payload"] = json.loads(request.content)
            return httpx.Response(
                200,
                json={
                    "choices": [{
                        "message": {"content": '{"ranked_ids":[20,10]}'}
                    }]
                },
            )

        settings = Settings(
            DATABASE_URL="postgresql+asyncpg://user:pass@localhost/db",
            OPENROUTER_API_KEY="test-secret",
        )
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            transport = OpenRouterTransport(settings, client)
            ordered = await rerank_chunks(
                transport,
                "Find memories relevant to the moonlit ruins.",
                candidates,
            )

        self.assertEqual(ordered, [20, 10])
        self.assertEqual(captured["payload"]["model"], "deepseek/deepseek-v4.1-flash-1017")
        self.assertEqual(captured["payload"]["max_tokens"], 256)
        self.assertEqual(captured["payload"]["messages"][0]["role"], "system")
        self.assertNotIn("test-secret", repr(captured["payload"]))

    async def test_reranker_fails_open_for_malformed_or_untrusted_ids(self):
        candidates = [
            {"id": 10, "text": "first", "chapter_number": 1},
            {"id": 20, "text": "second", "chapter_number": 2},
        ]
        for content in (
            "not json",
            '{"ranked_ids":[10,999]}',
            '{"ranked_ids":[10,10]}',
            '{"ranked_ids":["10",20]}',
            '{"ranked_ids":[20]}',
        ):
            with self.subTest(content=content):
                async def respond(request):
                    return httpx.Response(
                        200,
                        json={"choices": [{"message": {"content": content}}]},
                    )

                settings = Settings(
                    DATABASE_URL="postgresql+asyncpg://user:pass@localhost/db",
                    OPENROUTER_API_KEY="test-secret",
                )
                async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
                    transport = OpenRouterTransport(settings, client)
                    result = await rerank_chunks(transport, "query", candidates)
                self.assertIsNone(result)

    async def test_provider_failure_falls_back_and_cancel_propagates(self):
        class FailingTransport:
            async def complete(self, *args, **kwargs):
                raise RuntimeError("private provider body")

        result = await rerank_chunks(
            FailingTransport(),
            "query",
            [{"id": 1, "text": "candidate", "chapter_number": 1}],
        )
        self.assertIsNone(result)

        class CancellingTransport:
            async def complete(self, *args, **kwargs):
                raise asyncio.CancelledError

        with self.assertRaises(asyncio.CancelledError):
            await rerank_chunks(
                CancellingTransport(),
                "query",
                [{"id": 1, "text": "candidate", "chapter_number": 1}],
            )

    async def test_reranker_bounds_candidate_count_and_input_text(self):
        captured = {}

        def respond(request):
            captured["payload"] = json.loads(request.content)
            return httpx.Response(200, json={"choices": [{"message": {"content": "{}"}}]})

        settings = Settings(
            DATABASE_URL="postgresql+asyncpg://user:pass@localhost/db",
            OPENROUTER_API_KEY="test-secret",
        )
        candidates = [
            {"id": index + 1, "text": "x" * 5000, "chapter_number": index}
            for index in range(MAX_RERANK_CANDIDATES + 5)
        ]
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            transport = OpenRouterTransport(settings, client)
            result = await rerank_chunks(transport, "q" * 5000, candidates)

        self.assertIsNone(result)
        artifact = json.loads(captured["payload"]["messages"][1]["content"])
        self.assertLessEqual(len(artifact["candidates"]), MAX_RERANK_CANDIDATES)
        self.assertLessEqual(len(artifact["query"]), 2000)
        self.assertLessEqual(max(len(item["text"]) for item in artifact["candidates"]), 1000)

    async def test_call_accounting_hook_runs_before_provider_request(self):
        events = []

        class RecordingTransport:
            async def complete(self, *args, **kwargs):
                events.append("request")
                from ai_novel.llm.openrouter import CompletionResult, CompletionMetadata

                return CompletionResult(
                    '{"ranked_ids":[1]}',
                    CompletionMetadata("thedrummer/cydonia-24b-v4.1", None, None, None, None, None),
                )

        async def account_call():
            events.append("account")

        result = await rerank_chunks(
            RecordingTransport(),
            "query",
            [{"id": 1, "text": "candidate", "chapter_number": 1}],
            before_call=account_call,
        )

        self.assertEqual(events, ["account", "request"])
        self.assertEqual(result, [1])


if __name__ == "__main__":
    unittest.main()
