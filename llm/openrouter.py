"""Centralized, privacy-conscious OpenRouter Chat Completions transport."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import logging
import math
import re
from email.utils import parsedate_to_datetime
from typing import Any, Literal

import httpx

from ..config import CYDONIA, DEEPSEEK, Settings

logger = logging.getLogger(__name__)


Role = Literal["writer", "reviser", "brain", "analysis", "reranker", "proofreader"]
_ROLE_MAX_TOKENS = {
    "writer": 24000,
    "reviser": 24000,
    "brain": 131072,
    "analysis": 16384,
    "reranker": 8192,
    "proofreader": 4096,
}
_MAX_RETRY_AFTER_SECONDS = 86400

# Roles whose replies are parsed as JSON. UnslopNemo does not advertise
# response_format on OpenRouter, so JSON mode is never requested from it.
_JSON_ROLES = frozenset({"brain", "analysis", "reranker", "proofreader"})
_ROLE_TEMPERATURE = {"brain": 0.6, "analysis": 0.2, "reranker": 0.0, "proofreader": 0.2}


class OpenRouterError(Exception):
    """Base class for safe-to-display transport errors."""

    retryable = False
    remote_completion_possible = False


class ConfigurationError(OpenRouterError):
    """Local OpenRouter client configuration is invalid."""


class AuthenticationError(OpenRouterError):
    """OpenRouter rejected the configured credentials or access."""


class ClientRequestError(OpenRouterError):
    """The request was rejected and should not be retried as-is."""


class ModelDeniedError(ClientRequestError):
    """The requested model is unavailable or access to it was denied."""


class NoCreditsError(OpenRouterError):
    """The provider account has no available credits."""


class RateLimitError(OpenRouterError):
    """The provider rate limit was reached."""

    retryable = True

    def __init__(self, retry_after_seconds: float | None = None) -> None:
        super().__init__("OpenRouter rate limit reached")
        self.retry_after_seconds = retry_after_seconds


class ServiceUnavailableError(OpenRouterError):
    """OpenRouter reported a retryable service outage."""

    retryable = True

    def __init__(self, retry_after_seconds: float | None = None) -> None:
        super().__init__("OpenRouter service temporarily unavailable")
        self.retry_after_seconds = retry_after_seconds


class ProviderServerError(OpenRouterError):
    """OpenRouter returned a retryable server failure."""

    retryable = True

    def __init__(self, retry_after_seconds: float | None = None) -> None:
        super().__init__("OpenRouter request failed temporarily")
        self.retry_after_seconds = retry_after_seconds


class TransportError(OpenRouterError):
    """A network failure left remote completion status ambiguous."""

    remote_completion_possible = True

    def __init__(self) -> None:
        super().__init__("OpenRouter request failed; remote completion may have occurred")


class ResponseError(OpenRouterError):
    """The provider response was not a valid Chat Completions response."""


@dataclass(frozen=True)
class CompletionMetadata:
    model: str
    request_id: str | None
    prompt_tokens: int | None
    completion_tokens: int | None
    total_tokens: int | None
    finish_reason: str | None
    cost_usd: float | None = None


@dataclass(frozen=True)
class CompletionResult:
    text: str
    metadata: CompletionMetadata


class OpenRouterTransport:
    """Send Chat Completions through an application-owned reusable client."""

    def __init__(self, settings: Settings, client: httpx.AsyncClient) -> None:
        api_key = settings.OPENROUTER_API_KEY
        if not isinstance(api_key, str) or not api_key.strip():
            raise ConfigurationError("OpenRouter API key is not configured")
        self._api_key = api_key.strip()
        self._endpoint = f"{settings.OPENROUTER_BASE_URL.rstrip('/')}/chat/completions"
        self._client = client
        self._timeout = settings.OPENROUTER_REQUEST_TIMEOUT_SECONDS
        self._default_max_tokens = settings.OPENROUTER_SECTION_MAX_OUTPUT_TOKENS
        self._models: dict[str, str] = {
            "writer": settings.OPENROUTER_WRITER_MODEL,
            "reviser": settings.OPENROUTER_REVISER_MODEL,
            "brain": settings.OPENROUTER_BRAIN_MODEL,
            "analysis": settings.OPENROUTER_ANALYSIS_MODEL,
            "reranker": settings.OPENROUTER_RERANKER_MODEL,
            "proofreader": settings.OPENROUTER_PROOFREADER_MODEL,
        }
        self._temperatures = {
            **_ROLE_TEMPERATURE,
            "writer": settings.OPENROUTER_WRITER_TEMPERATURE,
            "reviser": settings.OPENROUTER_WRITER_TEMPERATURE,
        }

    async def complete(
        self,
        role: Role | str,
        *,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int | None = None,
    ) -> CompletionResult:
        """Request one completion; retry policy belongs to the caller."""
        model = self._models.get(role)
        if model is None:
            raise ValueError("Unsupported OpenRouter role")
        if not isinstance(system_prompt, str) or not isinstance(user_prompt, str):
            raise TypeError("System and user prompts must be strings")
        token_limit = self._default_max_tokens if max_tokens is None else max_tokens
        if isinstance(token_limit, bool) or not isinstance(token_limit, int) or token_limit < 1:
            raise ValueError("max_tokens must be a positive integer")
        if token_limit > _ROLE_MAX_TOKENS[role]:
            raise ValueError("max_tokens exceeds the configured role model limit")

        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "max_tokens": token_limit,
            "temperature": self._temperatures[role],
            "provider": {"sort": "price", "allow_fallbacks": True},
        }
        if role in ("writer", "reviser"):
            payload["repetition_penalty"] = 1.05
        if model == DEEPSEEK:
            # Hidden reasoning is billed as output and is not needed here.
            payload["reasoning"] = {"enabled": False}
        if role in _JSON_ROLES and model in (CYDONIA, DEEPSEEK):
            payload["response_format"] = {"type": "json_object"}
            if model == DEEPSEEK:
                # Many hosts serve it; skip those that would ignore JSON mode.
                payload["provider"]["require_parameters"] = True
        try:
            response = await self._client.post(
                self._endpoint,
                json=payload,
                headers={"Authorization": f"Bearer {self._api_key}"},
                timeout=self._timeout,
            )
        except (httpx.RequestError, OSError):
            # httpcore/anyio occasionally leak a raw ssl/OS-level error instead of
            # wrapping it as httpx.RequestError; treat it the same ambiguous way.
            raise TransportError() from None

        if response.status_code == 401:
            raise AuthenticationError("OpenRouter rejected the request")
        if response.status_code == 403 or response.status_code == 404:
            raise ModelDeniedError("OpenRouter model is unavailable")
        if response.status_code == 402:
            raise NoCreditsError("OpenRouter account has no available credits")
        if response.status_code == 429:
            raise RateLimitError(_retry_after_seconds(response.headers.get("Retry-After")))
        if response.status_code == 503:
            raise ServiceUnavailableError(
                _retry_after_seconds(response.headers.get("Retry-After"))
            )
        if 400 <= response.status_code < 500:
            # Server-log-only preview (never surfaced via the API/error_message)
            # so an otherwise-generic 4xx (e.g. an upstream content-policy
            # rejection) can be diagnosed without reproducing it.
            logger.warning(
                "OpenRouter rejected request with status %s; body preview: %r",
                response.status_code,
                response.text[:500],
            )
            raise ClientRequestError("OpenRouter rejected the request")
        if 500 <= response.status_code < 600:
            raise ProviderServerError(
                _retry_after_seconds(response.headers.get("Retry-After"))
            )

        try:
            data = response.json()
            choice = data["choices"][0]
            text = choice["message"]["content"]
            if not isinstance(text, str) or not text.strip():
                raise TypeError
        except (ValueError, KeyError, IndexError, TypeError):
            raise ResponseError("OpenRouter returned an invalid completion response") from None

        usage = data.get("usage") if isinstance(data, dict) else None
        usage = usage if isinstance(usage, dict) else {}
        finish_reason = choice.get("finish_reason")
        if not isinstance(finish_reason, str) or not _SAFE_METADATA.fullmatch(finish_reason):
            finish_reason = None
        request_id = data.get("id")
        if not isinstance(request_id, str) or not _SAFE_METADATA.fullmatch(request_id):
            request_id = None

        return CompletionResult(
            text=text,
            metadata=CompletionMetadata(
                model=model,
                request_id=request_id,
                prompt_tokens=_token_count(usage.get("prompt_tokens")),
                completion_tokens=_token_count(usage.get("completion_tokens")),
                total_tokens=_token_count(usage.get("total_tokens")),
                finish_reason=finish_reason,
                cost_usd=_cost(usage.get("cost")),
            ),
        )


_SAFE_METADATA = re.compile(r"[A-Za-z0-9_.:-]{1,128}\Z")


def _token_count(value: Any) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    return None


def _cost(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)) and value >= 0 and math.isfinite(value):
        return float(value)
    return None


def _retry_after_seconds(value: str | None) -> float | None:
    if not value:
        return None
    try:
        seconds = float(value)
        return (
            seconds
            if math.isfinite(seconds) and 0 <= seconds <= _MAX_RETRY_AFTER_SECONDS
            else None
        )
    except ValueError:
        try:
            retry_at = parsedate_to_datetime(value)
            if retry_at.tzinfo is None:
                retry_at = retry_at.replace(tzinfo=timezone.utc)
            seconds = max(0.0, (retry_at - datetime.now(timezone.utc)).total_seconds())
            return seconds if seconds <= _MAX_RETRY_AFTER_SECONDS else None
        except (TypeError, ValueError, OverflowError):
            return None
