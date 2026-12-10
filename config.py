"""Application configuration loaded from the process environment."""

from dataclasses import dataclass, field
import ipaddress
import os
import re
from urllib.parse import parse_qs, urlsplit


MINIROUTER_BASE_URL_DEFAULT = "https://api.minirouter.sh/v1"
# thedrummer/unslopnemo-12b and the "-instruct" suffixed meta/ ids were dropped
# from MiniRouter's catalog (confirmed live against /v1/models); zai/glm-4.7-flash
# was the provider's own recommended creative-writing/roleplay model at a
# comparable price and passed a live uncensored-content check before being
# adopted here. Chapters kept overshooting their target length by 40-75%
# even after a concrete numeric length ceiling replaced a vague one in the
# prompt; a live side-by-side (same length-ceiling prompt, several trials
# each) showed zai/glm-5.3-flash landing near or slightly over the ceiling
# every time (worst case ~6% over) versus glm-4.7-flash's worst case ~36%
# over, and it separately passed the same uncensored-content check with
# noticeably stronger prose. Same model family/lineage, price difference is
# negligible per chapter.
MINIROUTER_WRITER_MODEL_DEFAULT = "zai/glm-5.3-flash"
MINIROUTER_BRAIN_MODEL_DEFAULT = "meta/llama-3.3-70b"
MINIROUTER_RERANKER_MODEL_DEFAULT = "inclusionai/ling-3.0-flash"
MINIROUTER_PROOFREADER_MODEL_DEFAULT = "meta/llama-3.1-8b"


@dataclass(frozen=True)
class Settings:
    """Validated settings without exposing credentials in repr output."""

    DATABASE_URL: str = field(repr=False)
    MINIROUTER_API_KEY: str | None = field(default=None, repr=False)
    MINIROUTER_BASE_URL: str = MINIROUTER_BASE_URL_DEFAULT
    MINIROUTER_WRITER_MODEL: str = MINIROUTER_WRITER_MODEL_DEFAULT
    MINIROUTER_BRAIN_MODEL: str = MINIROUTER_BRAIN_MODEL_DEFAULT
    MINIROUTER_ANALYSIS_MODEL: str = MINIROUTER_WRITER_MODEL_DEFAULT
    MINIROUTER_RERANKER_MODEL: str = MINIROUTER_RERANKER_MODEL_DEFAULT
    MINIROUTER_PROOFREADER_MODEL: str = MINIROUTER_PROOFREADER_MODEL_DEFAULT
    MINIROUTER_JOB_TIMEOUT_MINUTES: int = 60
    # Production incident: a chapter published with an obvious duplicated
    # passage because the bounded revision budget ran out before it got
    # fixed. structure.duplicated_passage is now a hard-blocking code (see
    # pipeline._HARD_BLOCKING_CODES), so it deserves more chances to
    # actually get fixed instead of stalling the job in warning_review;
    # WRITER_MAX_CALLS is raised in proportion so the extra revision rounds
    # have writer-call budget to spend (the sum below must still equal
    # MAX_CALLS -- see test_minirouter_operational_defaults_are_bounded).
    # ANALYSIS_MAX_CALLS is raised again on top of that: the analysis
    # stage's own _stage() retries were separately raised from 1 to 2
    # (ChapterAnalysis is the most complex, least reliable schema any stage
    # produces), which increases how many analysis calls one validation
    # round can spend -- a job hit role_budget_exhausted on the analysis
    # role specifically, mid-revision, well before its writer/brain/
    # reranker budgets were anywhere close to their own ceilings.
    MINIROUTER_MAX_CALLS: int = 44
    MINIROUTER_WRITER_MAX_CALLS: int = 28
    MINIROUTER_BRAIN_MAX_CALLS: int = 3
    MINIROUTER_ANALYSIS_MAX_CALLS: int = 12
    MINIROUTER_RERANKER_MAX_CALLS: int = 1
    MINIROUTER_MAX_REVISIONS_PER_STAGE: int = 4
    MINIROUTER_AMBIGUOUS_RETRY_MAX: int = 1
    MINIROUTER_MAX_SECTIONS: int = 6
    MINIROUTER_SECTION_TARGET_WORDS: int = 1250
    MINIROUTER_SECTION_MAX_OUTPUT_TOKENS: int = 24000
    MINIROUTER_REQUEST_TIMEOUT_SECONDS: int = 240

    def __post_init__(self) -> None:
        _validate_base_url(self.MINIROUTER_BASE_URL)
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
            MINIROUTER_API_KEY=(
                os.environ.get("minirouter_api_key", "").strip() or None
            ),
            MINIROUTER_BASE_URL=os.environ.get(
                "MINIROUTER_BASE_URL", MINIROUTER_BASE_URL_DEFAULT
            ),
            MINIROUTER_WRITER_MODEL=os.environ.get(
                "MINIROUTER_WRITER_MODEL", MINIROUTER_WRITER_MODEL_DEFAULT
            ),
            MINIROUTER_BRAIN_MODEL=os.environ.get(
                "MINIROUTER_BRAIN_MODEL", MINIROUTER_BRAIN_MODEL_DEFAULT
            ),
            MINIROUTER_ANALYSIS_MODEL=os.environ.get(
                "MINIROUTER_ANALYSIS_MODEL", MINIROUTER_WRITER_MODEL_DEFAULT
            ),
            MINIROUTER_RERANKER_MODEL=os.environ.get(
                "MINIROUTER_RERANKER_MODEL", MINIROUTER_RERANKER_MODEL_DEFAULT
            ),
            MINIROUTER_PROOFREADER_MODEL=os.environ.get(
                "MINIROUTER_PROOFREADER_MODEL", MINIROUTER_PROOFREADER_MODEL_DEFAULT
            ),
            MINIROUTER_JOB_TIMEOUT_MINUTES=_env_int(
                "MINIROUTER_JOB_TIMEOUT_MINUTES", 60
            ),
            MINIROUTER_MAX_CALLS=_env_int("MINIROUTER_MAX_CALLS", 44),
            MINIROUTER_WRITER_MAX_CALLS=_env_int("MINIROUTER_WRITER_MAX_CALLS", 28),
            MINIROUTER_BRAIN_MAX_CALLS=_env_int("MINIROUTER_BRAIN_MAX_CALLS", 3),
            MINIROUTER_ANALYSIS_MAX_CALLS=_env_int("MINIROUTER_ANALYSIS_MAX_CALLS", 12),
            MINIROUTER_RERANKER_MAX_CALLS=_env_int("MINIROUTER_RERANKER_MAX_CALLS", 1),
            MINIROUTER_MAX_REVISIONS_PER_STAGE=_env_int(
                "MINIROUTER_MAX_REVISIONS_PER_STAGE", 4
            ),
            MINIROUTER_AMBIGUOUS_RETRY_MAX=_env_int(
                "MINIROUTER_AMBIGUOUS_RETRY_MAX", 1
            ),
            MINIROUTER_MAX_SECTIONS=_env_int("MINIROUTER_MAX_SECTIONS", 6),
            MINIROUTER_SECTION_TARGET_WORDS=_env_int(
                "MINIROUTER_SECTION_TARGET_WORDS", 1250
            ),
            MINIROUTER_SECTION_MAX_OUTPUT_TOKENS=_env_int(
                "MINIROUTER_SECTION_MAX_OUTPUT_TOKENS", 24000
            ),
            MINIROUTER_REQUEST_TIMEOUT_SECONDS=_env_int(
                "MINIROUTER_REQUEST_TIMEOUT_SECONDS", 240
            ),
        )


def _env_int(name: str, default: int) -> int:
    raw_value = os.environ.get(name)
    if raw_value is None:
        return default
    try:
        return int(raw_value)
    except ValueError:
        raise ValueError(f"{name} must be an integer") from None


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
        raise ValueError("MINIROUTER_BASE_URL must be a valid HTTP(S) base URL")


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
        settings.MINIROUTER_WRITER_MODEL,
        settings.MINIROUTER_BRAIN_MODEL,
        settings.MINIROUTER_ANALYSIS_MODEL,
        settings.MINIROUTER_RERANKER_MODEL,
        settings.MINIROUTER_PROOFREADER_MODEL,
    )
    if any(not isinstance(model_id, str) or not model_id.strip() for model_id in model_ids):
        raise ValueError("MiniRouter role model IDs must be non-empty strings")

    bounded_values = (
        ("MINIROUTER_JOB_TIMEOUT_MINUTES", settings.MINIROUTER_JOB_TIMEOUT_MINUTES, 1, 60),
        ("MINIROUTER_MAX_CALLS", settings.MINIROUTER_MAX_CALLS, 1, 60),
        ("MINIROUTER_WRITER_MAX_CALLS", settings.MINIROUTER_WRITER_MAX_CALLS, 0, 40),
        ("MINIROUTER_BRAIN_MAX_CALLS", settings.MINIROUTER_BRAIN_MAX_CALLS, 0, 40),
        ("MINIROUTER_ANALYSIS_MAX_CALLS", settings.MINIROUTER_ANALYSIS_MAX_CALLS, 0, 40),
        ("MINIROUTER_RERANKER_MAX_CALLS", settings.MINIROUTER_RERANKER_MAX_CALLS, 0, 40),
        (
            "MINIROUTER_MAX_REVISIONS_PER_STAGE",
            settings.MINIROUTER_MAX_REVISIONS_PER_STAGE,
            0,
            6,
        ),
        ("MINIROUTER_AMBIGUOUS_RETRY_MAX", settings.MINIROUTER_AMBIGUOUS_RETRY_MAX, 0, 1),
        ("MINIROUTER_MAX_SECTIONS", settings.MINIROUTER_MAX_SECTIONS, 1, 24),
        ("MINIROUTER_SECTION_TARGET_WORDS", settings.MINIROUTER_SECTION_TARGET_WORDS, 1, 15000),
        (
            "MINIROUTER_SECTION_MAX_OUTPUT_TOKENS",
            settings.MINIROUTER_SECTION_MAX_OUTPUT_TOKENS,
            1,
            28000,
        ),
        (
            "MINIROUTER_REQUEST_TIMEOUT_SECONDS",
            settings.MINIROUTER_REQUEST_TIMEOUT_SECONDS,
            1,
            300,
        ),
    )
    for name, value, minimum, maximum in bounded_values:
        if isinstance(value, bool) or not isinstance(value, int) or not minimum <= value <= maximum:
            raise ValueError(f"{name} must be between {minimum} and {maximum}")

    role_call_total = sum(
        (
            settings.MINIROUTER_WRITER_MAX_CALLS,
            settings.MINIROUTER_BRAIN_MAX_CALLS,
            settings.MINIROUTER_ANALYSIS_MAX_CALLS,
            settings.MINIROUTER_RERANKER_MAX_CALLS,
        )
    )
    if role_call_total > settings.MINIROUTER_MAX_CALLS:
        raise ValueError("MiniRouter per-role call ceilings cannot exceed MINIROUTER_MAX_CALLS")
