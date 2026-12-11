"""Application configuration loaded from the process environment."""

from dataclasses import dataclass, field
import ipaddress
import os
import re
from urllib.parse import parse_qs, urlsplit


OPENROUTER_BASE_URL_DEFAULT = "https://openrouter.ai/api/v1"
CYDONIA = "thedrummer/cydonia-24b-v4.1"
UNSLOPNEMO = "thedrummer/unslopnemo-12b"
DEEPSEEK = "deepseek/deepseek-v4.1-flash-1017"
ALLOWED_MODELS = (DEEPSEEK, CYDONIA, UNSLOPNEMO)

# One model does everything. Cydonia and UnslopNemo stay available by setting
# the matching OPENROUTER_*_MODEL variable.
OPENROUTER_WRITER_MODEL_DEFAULT = DEEPSEEK
OPENROUTER_BRAIN_MODEL_DEFAULT = DEEPSEEK
OPENROUTER_ANALYSIS_MODEL_DEFAULT = DEEPSEEK
OPENROUTER_RERANKER_MODEL_DEFAULT = DEEPSEEK
OPENROUTER_PROOFREADER_MODEL_DEFAULT = DEEPSEEK
# Corrections (section rewrites, cliche fixes, extending short sections).
OPENROUTER_REVISER_MODEL_DEFAULT = DEEPSEEK


@dataclass(frozen=True)
class Settings:
    """Validated settings without exposing credentials in repr output."""

    DATABASE_URL: str = field(repr=False)
    OPENROUTER_API_KEY: str | None = field(default=None, repr=False)
    OPENROUTER_BASE_URL: str = OPENROUTER_BASE_URL_DEFAULT
    OPENROUTER_WRITER_MODEL: str = OPENROUTER_WRITER_MODEL_DEFAULT
    OPENROUTER_BRAIN_MODEL: str = OPENROUTER_BRAIN_MODEL_DEFAULT
    OPENROUTER_ANALYSIS_MODEL: str = OPENROUTER_ANALYSIS_MODEL_DEFAULT
    OPENROUTER_RERANKER_MODEL: str = OPENROUTER_RERANKER_MODEL_DEFAULT
    OPENROUTER_PROOFREADER_MODEL: str = OPENROUTER_PROOFREADER_MODEL_DEFAULT
    OPENROUTER_REVISER_MODEL: str = OPENROUTER_REVISER_MODEL_DEFAULT
    OPENROUTER_JOB_TIMEOUT_MINUTES: int = 60
    # Production incident: a chapter published with an obvious duplicated
    # passage because the bounded revision budget ran out before it got
    # fixed. structure.duplicated_passage is now a hard-blocking code (see
    # pipeline._HARD_BLOCKING_CODES), so it deserves more chances to
    # actually get fixed instead of stalling the job in warning_review;
    # WRITER_MAX_CALLS is raised in proportion so the extra revision rounds
    # have writer-call budget to spend (the sum below must still equal
    # MAX_CALLS -- see test_openrouter_operational_defaults_are_bounded).
    # ANALYSIS_MAX_CALLS is raised again on top of that: the analysis
    # stage's own _stage() retries were separately raised from 1 to 2
    # (ChapterAnalysis is the most complex, least reliable schema any stage
    # produces), which increases how many analysis calls one validation
    # round can spend -- a job hit role_budget_exhausted on the analysis
    # role specifically, mid-revision, well before its writer/brain/
    # reranker budgets were anywhere close to their own ceilings.
    OPENROUTER_MAX_CALLS: int = 49
    OPENROUTER_WRITER_MAX_CALLS: int = 28
    OPENROUTER_BRAIN_MAX_CALLS: int = 8
    OPENROUTER_ANALYSIS_MAX_CALLS: int = 12
    OPENROUTER_RERANKER_MAX_CALLS: int = 1
    OPENROUTER_MAX_REVISIONS_PER_STAGE: int = 2
    OPENROUTER_AMBIGUOUS_RETRY_MAX: int = 1
    OPENROUTER_MAX_SECTIONS: int = 6
    OPENROUTER_SECTION_TARGET_WORDS: int = 1250
    OPENROUTER_SECTION_MAX_OUTPUT_TOKENS: int = 24000
    OPENROUTER_REQUEST_TIMEOUT_SECONDS: int = 240
    OPENROUTER_WRITER_TEMPERATURE: float = 0.65
    # Proofreading re-sends the whole chapter for advisory-only notes.
    OPENROUTER_PROOFREAD: bool = False
    # Fresh attempts at a chapter that failed its checks, before the run stops.
    OPENROUTER_AUTO_RETRY: int = 1

    def __post_init__(self) -> None:
        _validate_base_url(self.OPENROUTER_BASE_URL)
        _validate_settings_bounds(self)

    @classmethod
    def from_env(cls) -> "Settings":
        database_url = os.environ.get("DATABASE_URL")
        if not database_url:
            raise ValueError("DATABASE_URL is required")

        try:
            parsed = urlsplit(database_url)
            port = parsed.port
            socket_hosts = parse_qs(parsed.query, keep_blank_values=True).get(
                "host", []
            )
            has_socket_host = (
                len(socket_hosts) == 1 and socket_hosts[0].startswith("/")
            )
            valid_url = (
                parsed.scheme == "postgresql+asyncpg"
                and bool(parsed.path.strip("/"))
                and (bool(parsed.hostname) or has_socket_host)
                and (port is None or 1 <= port <= 65535)
            )
        except ValueError:
            valid_url = False

        if not valid_url:
            raise ValueError("DATABASE_URL must be a valid async PostgreSQL URL")

        return cls(
            DATABASE_URL=database_url,
            OPENROUTER_API_KEY=(
                os.environ.get("OPENROUTER_API_KEY", "").strip() or None
            ),
            OPENROUTER_BASE_URL=os.environ.get(
                "OPENROUTER_BASE_URL", OPENROUTER_BASE_URL_DEFAULT
            ),
            OPENROUTER_WRITER_MODEL=os.environ.get(
                "OPENROUTER_WRITER_MODEL", OPENROUTER_WRITER_MODEL_DEFAULT
            ),
            OPENROUTER_BRAIN_MODEL=os.environ.get(
                "OPENROUTER_BRAIN_MODEL", OPENROUTER_BRAIN_MODEL_DEFAULT
            ),
            OPENROUTER_ANALYSIS_MODEL=os.environ.get(
                "OPENROUTER_ANALYSIS_MODEL", OPENROUTER_ANALYSIS_MODEL_DEFAULT
            ),
            OPENROUTER_RERANKER_MODEL=os.environ.get(
                "OPENROUTER_RERANKER_MODEL", OPENROUTER_RERANKER_MODEL_DEFAULT
            ),
            OPENROUTER_PROOFREADER_MODEL=os.environ.get(
                "OPENROUTER_PROOFREADER_MODEL", OPENROUTER_PROOFREADER_MODEL_DEFAULT
            ),
            OPENROUTER_REVISER_MODEL=os.environ.get(
                "OPENROUTER_REVISER_MODEL", OPENROUTER_REVISER_MODEL_DEFAULT
            ),
            OPENROUTER_JOB_TIMEOUT_MINUTES=_env_int(
                "OPENROUTER_JOB_TIMEOUT_MINUTES", 60
            ),
            OPENROUTER_MAX_CALLS=_env_int("OPENROUTER_MAX_CALLS", 49),
            OPENROUTER_WRITER_MAX_CALLS=_env_int("OPENROUTER_WRITER_MAX_CALLS", 28),
            OPENROUTER_BRAIN_MAX_CALLS=_env_int("OPENROUTER_BRAIN_MAX_CALLS", 8),
            OPENROUTER_ANALYSIS_MAX_CALLS=_env_int("OPENROUTER_ANALYSIS_MAX_CALLS", 12),
            OPENROUTER_RERANKER_MAX_CALLS=_env_int("OPENROUTER_RERANKER_MAX_CALLS", 1),
            OPENROUTER_MAX_REVISIONS_PER_STAGE=_env_int(
                "OPENROUTER_MAX_REVISIONS_PER_STAGE", 2
            ),
            OPENROUTER_AMBIGUOUS_RETRY_MAX=_env_int(
                "OPENROUTER_AMBIGUOUS_RETRY_MAX", 1
            ),
            OPENROUTER_MAX_SECTIONS=_env_int("OPENROUTER_MAX_SECTIONS", 6),
            OPENROUTER_SECTION_TARGET_WORDS=_env_int(
                "OPENROUTER_SECTION_TARGET_WORDS", 1250
            ),
            OPENROUTER_SECTION_MAX_OUTPUT_TOKENS=_env_int(
                "OPENROUTER_SECTION_MAX_OUTPUT_TOKENS", 24000
            ),
            OPENROUTER_REQUEST_TIMEOUT_SECONDS=_env_int(
                "OPENROUTER_REQUEST_TIMEOUT_SECONDS", 240
            ),
            OPENROUTER_WRITER_TEMPERATURE=_env_float(
                "OPENROUTER_WRITER_TEMPERATURE", 0.65
            ),
            OPENROUTER_AUTO_RETRY=_env_int("OPENROUTER_AUTO_RETRY", 1),
            OPENROUTER_PROOFREAD=os.environ.get("OPENROUTER_PROOFREAD", "").strip().lower()
            in {"1", "true", "yes", "on"},
        )


def _env_int(name: str, default: int) -> int:
    raw_value = os.environ.get(name)
    if raw_value is None:
        return default
    try:
        return int(raw_value)
    except ValueError:
        raise ValueError(f"{name} must be an integer") from None


def _env_float(name: str, default: float) -> float:
    raw_value = os.environ.get(name)
    if raw_value is None:
        return default
    try:
        return float(raw_value)
    except ValueError:
        raise ValueError(f"{name} must be a number") from None


def _validate_base_url(base_url: str) -> None:
    try:
        parsed = urlsplit(base_url)
        port = parsed.port
        valid_url = (
            parsed.scheme in {"http", "https"}
            and bool(parsed.hostname)
            and _is_valid_hostname(parsed.hostname)
            and not any(character.isspace() for character in base_url)
            and not parsed.username
            and not parsed.password
            and not parsed.query
            and not parsed.fragment
            and (port is None or 1 <= port <= 65535)
        )
    except (AttributeError, TypeError, ValueError):
        valid_url = False
    if not valid_url:
        raise ValueError("OPENROUTER_BASE_URL must be a valid HTTP(S) base URL")


def _is_valid_hostname(hostname: str) -> bool:
    try:
        ipaddress.ip_address(hostname)
        return True
    except ValueError:
        if ":" in hostname or len(hostname) > 253:
            return False
        dns_name = hostname[:-1] if hostname.endswith(".") else hostname
        labels = dns_name.split(".")
        return all(
            1 <= len(label) <= 63
            and re.fullmatch(r"[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?", label)
            for label in labels
        )


def _validate_settings_bounds(settings: Settings) -> None:
    model_ids = (
        settings.OPENROUTER_WRITER_MODEL,
        settings.OPENROUTER_BRAIN_MODEL,
        settings.OPENROUTER_ANALYSIS_MODEL,
        settings.OPENROUTER_RERANKER_MODEL,
        settings.OPENROUTER_PROOFREADER_MODEL,
        settings.OPENROUTER_REVISER_MODEL,
    )
    if any(not isinstance(model_id, str) or not model_id.strip() for model_id in model_ids):
        raise ValueError("OpenRouter role model IDs must be non-empty strings")
    if any(model_id not in ALLOWED_MODELS for model_id in model_ids):
        raise ValueError(f"Model IDs must be one of: {', '.join(ALLOWED_MODELS)}")
    if not 0.0 <= settings.OPENROUTER_WRITER_TEMPERATURE <= 2.0:
        raise ValueError("OPENROUTER_WRITER_TEMPERATURE must be between 0 and 2")

    bounded_values = (
        ("OPENROUTER_AUTO_RETRY", settings.OPENROUTER_AUTO_RETRY, 0, 3),
        ("OPENROUTER_JOB_TIMEOUT_MINUTES", settings.OPENROUTER_JOB_TIMEOUT_MINUTES, 1, 60),
        ("OPENROUTER_MAX_CALLS", settings.OPENROUTER_MAX_CALLS, 1, 60),
        ("OPENROUTER_WRITER_MAX_CALLS", settings.OPENROUTER_WRITER_MAX_CALLS, 0, 40),
        ("OPENROUTER_BRAIN_MAX_CALLS", settings.OPENROUTER_BRAIN_MAX_CALLS, 0, 40),
        ("OPENROUTER_ANALYSIS_MAX_CALLS", settings.OPENROUTER_ANALYSIS_MAX_CALLS, 0, 40),
        ("OPENROUTER_RERANKER_MAX_CALLS", settings.OPENROUTER_RERANKER_MAX_CALLS, 0, 40),
        (
            "OPENROUTER_MAX_REVISIONS_PER_STAGE",
            settings.OPENROUTER_MAX_REVISIONS_PER_STAGE,
            0,
            6,
        ),
        ("OPENROUTER_AMBIGUOUS_RETRY_MAX", settings.OPENROUTER_AMBIGUOUS_RETRY_MAX, 0, 1),
        ("OPENROUTER_MAX_SECTIONS", settings.OPENROUTER_MAX_SECTIONS, 1, 24),
        ("OPENROUTER_SECTION_TARGET_WORDS", settings.OPENROUTER_SECTION_TARGET_WORDS, 1, 15000),
        (
            "OPENROUTER_SECTION_MAX_OUTPUT_TOKENS",
            settings.OPENROUTER_SECTION_MAX_OUTPUT_TOKENS,
            1,
            28000,
        ),
        (
            "OPENROUTER_REQUEST_TIMEOUT_SECONDS",
            settings.OPENROUTER_REQUEST_TIMEOUT_SECONDS,
            1,
            300,
        ),
    )
    for name, value, minimum, maximum in bounded_values:
        if isinstance(value, bool) or not isinstance(value, int) or not minimum <= value <= maximum:
            raise ValueError(f"{name} must be between {minimum} and {maximum}")

    role_call_total = sum(
        (
            settings.OPENROUTER_WRITER_MAX_CALLS,
            settings.OPENROUTER_BRAIN_MAX_CALLS,
            settings.OPENROUTER_ANALYSIS_MAX_CALLS,
            settings.OPENROUTER_RERANKER_MAX_CALLS,
        )
    )
    if role_call_total > settings.OPENROUTER_MAX_CALLS:
        raise ValueError("OpenRouter per-role call ceilings cannot exceed OPENROUTER_MAX_CALLS")
