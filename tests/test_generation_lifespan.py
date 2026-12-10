"""Lifecycle contract checks for durable generation worker wiring."""

from pathlib import Path
import unittest


MAIN = Path(__file__).parents[1] / "main.py"


class GenerationLifespanTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = MAIN.read_text(encoding="utf-8")

    def test_lifespan_checks_database_then_recovers_jobs_without_inference(self):
        self.assertIn("await conn.execute(text(\"SELECT 1\"))", self.source)
        self.assertIn("await app.state.generation_runner.recover()", self.source)
        self.assertNotIn(".complete(", self.source)
        self.assertNotIn("generate_embedding", self.source)

    def test_shutdown_stops_runner_closes_provider_client_and_disposes_engine(self):
        self.assertIn("await app.state.generation_runner.shutdown(grace_seconds=5.0)", self.source)
        self.assertIn("await provider_client.aclose()", self.source)
        self.assertIn("await engine.dispose()", self.source)

    def test_missing_provider_configuration_is_deferred_to_safe_job_failure(self):
        self.assertIn("if settings.OPENROUTER_API_KEY", self.source)
        self.assertIn('raise ConfigurationError("OpenRouter API key is not configured")', self.source)


if __name__ == "__main__":
    unittest.main()
