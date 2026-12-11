import os
import unittest
from unittest.mock import patch

from ai_novel.config import Settings


class SettingsTests(unittest.TestCase):
    DATABASE_URL = "postgresql+asyncpg://fiction_user:private-value@localhost/ai_serial_fiction"

    def test_missing_database_url_is_rejected(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(ValueError):
                Settings.from_env()

    def test_malformed_database_url_is_rejected(self):
        with patch.dict(os.environ, {"DATABASE_URL": "not a url"}, clear=True):
            with self.assertRaises(ValueError):
                Settings.from_env()

    def test_non_postgresql_database_url_is_rejected(self):
        with patch.dict(
            os.environ,
            {"DATABASE_URL": "sqlite+aiosqlite:///./local.db"},
            clear=True,
        ):
            with self.assertRaises(ValueError):
                Settings.from_env()

    def test_invalid_database_url_port_is_rejected(self):
        with patch.dict(
            os.environ,
            {"DATABASE_URL": "postgresql+asyncpg://user@localhost:invalid/db"},
            clear=True,
        ):
            with self.assertRaises(ValueError):
                Settings.from_env()

    def test_hostless_database_url_with_arbitrary_query_is_rejected(self):
        with patch.dict(
            os.environ,
            {"DATABASE_URL": "postgresql+asyncpg:///db?sslmode=require"},
            clear=True,
        ):
            with self.assertRaises(ValueError):
                Settings.from_env()

    def test_accepts_hostless_database_url_with_unix_socket_host(self):
        database_url = "postgresql+asyncpg:///db?host=/var/run/postgresql"
        with patch.dict(os.environ, {"DATABASE_URL": database_url}, clear=True):
            settings = Settings.from_env()

        self.assertEqual(settings.DATABASE_URL, database_url)

    def test_accepts_local_async_postgresql_url_without_exposing_secrets(self):
        with patch.dict(os.environ, {"DATABASE_URL": self.DATABASE_URL}, clear=True):
            settings = Settings.from_env()

        self.assertTrue(settings.DATABASE_URL.startswith("postgresql+asyncpg://"))
        self.assertNotIn("private-value", repr(settings))

    def test_openrouter_key_is_optional_and_uses_existing_environment_name(self):
        with patch.dict(os.environ, {"DATABASE_URL": self.DATABASE_URL}, clear=True):
            settings_without_key = Settings.from_env()

        self.assertIsNone(settings_without_key.OPENROUTER_API_KEY)

        with patch.dict(
            os.environ,
            {
                "DATABASE_URL": self.DATABASE_URL,
                "OPENROUTER_API_KEY": "dummy-openrouter-key",
            },
            clear=True,
        ):
            settings_with_key = Settings.from_env()

        self.assertEqual(settings_with_key.OPENROUTER_API_KEY, "dummy-openrouter-key")
        self.assertNotIn("dummy-openrouter-key", repr(settings_with_key))
        self.assertNotIn("wrong-case-key", repr(settings_with_key))

    def test_whitespace_openrouter_key_is_treated_as_absent(self):
        with patch.dict(
            os.environ,
            {"DATABASE_URL": self.DATABASE_URL, "OPENROUTER_API_KEY": " \t\n "},
            clear=True,
        ):
            settings = Settings.from_env()

        self.assertIsNone(settings.OPENROUTER_API_KEY)

    def test_openrouter_key_preserves_content_and_strips_outer_whitespace(self):
        with patch.dict(
            os.environ,
            {
                "DATABASE_URL": self.DATABASE_URL,
                "OPENROUTER_API_KEY": "  dummy key\twith spaces  ",
            },
            clear=True,
        ):
            settings = Settings.from_env()

        self.assertEqual(settings.OPENROUTER_API_KEY, "dummy key\twith spaces")

    def test_openrouter_role_model_defaults_and_base_url(self):
        with patch.dict(os.environ, {"DATABASE_URL": self.DATABASE_URL}, clear=True):
            settings = Settings.from_env()

        self.assertEqual(settings.OPENROUTER_BASE_URL, "https://openrouter.ai/api/v1")
        self.assertEqual(settings.OPENROUTER_WRITER_MODEL, "deepseek/deepseek-v4.1-flash-1017")
        self.assertEqual(settings.OPENROUTER_ANALYSIS_MODEL, "deepseek/deepseek-v4.1-flash-1017")
        self.assertEqual(settings.OPENROUTER_BRAIN_MODEL, "deepseek/deepseek-v4.1-flash-1017")
        self.assertEqual(settings.OPENROUTER_RERANKER_MODEL, "deepseek/deepseek-v4.1-flash-1017")
        self.assertEqual(settings.OPENROUTER_PROOFREADER_MODEL, "deepseek/deepseek-v4.1-flash-1017")

    def test_openrouter_operational_defaults_are_bounded(self):
        with patch.dict(os.environ, {"DATABASE_URL": self.DATABASE_URL}, clear=True):
            settings = Settings.from_env()

        self.assertEqual(settings.OPENROUTER_JOB_TIMEOUT_MINUTES, 60)
        self.assertEqual(settings.OPENROUTER_MAX_CALLS, 49)
        self.assertEqual(settings.OPENROUTER_MAX_REVISIONS_PER_STAGE, 2)
        self.assertEqual(settings.OPENROUTER_AMBIGUOUS_RETRY_MAX, 1)
        self.assertEqual(settings.OPENROUTER_MAX_SECTIONS, 6)
        self.assertEqual(settings.OPENROUTER_SECTION_TARGET_WORDS, 1250)
        self.assertEqual(settings.OPENROUTER_SECTION_MAX_OUTPUT_TOKENS, 24000)
        self.assertEqual(settings.OPENROUTER_REQUEST_TIMEOUT_SECONDS, 240)
        self.assertEqual(settings.OPENROUTER_RERANKER_MAX_CALLS, 1)
        self.assertEqual(
            settings.OPENROUTER_WRITER_MAX_CALLS
            + settings.OPENROUTER_BRAIN_MAX_CALLS
            + settings.OPENROUTER_ANALYSIS_MAX_CALLS
            + settings.OPENROUTER_RERANKER_MAX_CALLS,
            settings.OPENROUTER_MAX_CALLS,
        )

    def test_invalid_openrouter_base_url_is_rejected_without_echoing_it(self):
        bad_url = "file:///private/dummy-openrouter-key"
        with patch.dict(
            os.environ,
            {"DATABASE_URL": self.DATABASE_URL, "OPENROUTER_BASE_URL": bad_url},
            clear=True,
        ):
            with self.assertRaises(ValueError) as raised:
                Settings.from_env()

        self.assertNotIn(bad_url, str(raised.exception))
        self.assertNotIn("dummy-openrouter-key", str(raised.exception))

    def test_openrouter_base_url_rejects_invalid_hostname(self):
        bad_url = "https://^/v1"
        with patch.dict(
            os.environ,
            {"DATABASE_URL": self.DATABASE_URL, "OPENROUTER_BASE_URL": bad_url},
            clear=True,
        ):
            with self.assertRaises(ValueError):
                Settings.from_env()

    def test_openrouter_base_url_accepts_dns_localhost_ip_and_ipv6_hosts(self):
        for base_url in (
            "https://api.example.com/v1",
            "http://localhost/v1",
            "http://127.0.0.1:8080/v1",
            "https://[2001:db8::1]/v1",
        ):
            with self.subTest(base_url=base_url):
                with patch.dict(
                    os.environ,
                    {
                        "DATABASE_URL": self.DATABASE_URL,
                        "OPENROUTER_BASE_URL": base_url,
                    },
                    clear=True,
                ):
                    settings = Settings.from_env()

                self.assertEqual(settings.OPENROUTER_BASE_URL, base_url)

    def test_invalid_openrouter_timeout_and_budget_values_are_rejected(self):
        invalid_settings = (
            ("OPENROUTER_REQUEST_TIMEOUT_SECONDS", "0"),
            ("OPENROUTER_REQUEST_TIMEOUT_SECONDS", "301"),
            ("OPENROUTER_JOB_TIMEOUT_MINUTES", "61"),
            ("OPENROUTER_MAX_CALLS", "61"),
            ("OPENROUTER_MAX_REVISIONS_PER_STAGE", "7"),
            ("OPENROUTER_AMBIGUOUS_RETRY_MAX", "2"),
            ("OPENROUTER_MAX_SECTIONS", "0"),
            ("OPENROUTER_SECTION_TARGET_WORDS", "0"),
            ("OPENROUTER_SECTION_MAX_OUTPUT_TOKENS", "28001"),
        )
        for name, value in invalid_settings:
            with self.subTest(setting=name, value=value):
                with patch.dict(
                    os.environ,
                    {"DATABASE_URL": self.DATABASE_URL, name: value},
                    clear=True,
                ):
                    with self.assertRaises(ValueError):
                        Settings.from_env()

    def test_invalid_openrouter_number_is_rejected_without_echoing_key(self):
        dummy_key = "dummy-openrouter-key"
        with patch.dict(
            os.environ,
            {
                "DATABASE_URL": self.DATABASE_URL,
                "OPENROUTER_API_KEY": dummy_key,
                "OPENROUTER_REQUEST_TIMEOUT_SECONDS": "not-a-number",
            },
            clear=True,
        ):
            with self.assertRaises(ValueError) as raised:
                Settings.from_env()

        self.assertNotIn(dummy_key, str(raised.exception))

    def test_empty_openrouter_role_model_is_rejected(self):
        with patch.dict(
            os.environ,
            {
                "DATABASE_URL": self.DATABASE_URL,
                "OPENROUTER_WRITER_MODEL": " ",
            },
            clear=True,
        ):
            with self.assertRaises(ValueError):
                Settings.from_env()


if __name__ == "__main__":
    unittest.main()
