"""Static interaction contracts for story-scoped chapter generation UI."""

from pathlib import Path
import unittest


FRONTEND = Path(__file__).parents[1] / "frontend" / "index.html"


class GenerationFrontendTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.html = FRONTEND.read_text(encoding="utf-8")

    def test_generate_is_story_scoped_optional_and_bounded(self):
        self.assertIn("Generate next chapter", self.html)
        self.assertIn('maxlength="2000"', self.html)
        self.assertIn("steering: this.generationSteering.trim() || null", self.html)
        self.assertIn("!specExists || generationStarting", self.html)
        self.assertIn("/generation/jobs", self.html)

    def test_active_job_can_be_cancelled_and_polling_stops_on_terminal_state(self):
        self.assertIn("Cancel generation", self.html)
        self.assertIn("scheduleGenerationPoll()", self.html)
        self.assertIn("stopGenerationPolling()", self.html)
        self.assertIn("beforeUnmount() { this.stopGenerationPolling()", self.html)
        self.assertIn("this.generationActive) this.scheduleGenerationPoll()", self.html)

    def test_warning_draft_uses_revisioned_edit_and_revalidation_routes(self):
        self.assertIn("generationJob.status === 'warning_review'", self.html)
        self.assertIn("expected_revision: this.generationDraft.content_revision", self.html)
        self.assertIn("/revalidate", self.html)
        self.assertIn("maxlength=\"100000\"", self.html)

    def test_generation_content_uses_safe_vue_interpolation(self):
        self.assertNotIn("v-html", self.html)
        self.assertIn("{{ finding.message }}", self.html)
        self.assertIn("{{ generationJob.error_message }}", self.html)

    def test_published_chapter_refreshes_and_opens(self):
        self.assertIn("this.generationJob.status === 'published'", self.html)
        self.assertIn("await this.fetchChapters()", self.html)
        self.assertIn("await this.loadChapter(chapterId)", self.html)

    def test_contract_budget_and_best_effort_cancel_are_visible_without_internal_metadata(self):
        self.assertIn("generationArtifacts.contract", self.html)
        self.assertIn("changes_to_validate", self.html)
        self.assertIn("Cancellation is best-effort", self.html)
        self.assertIn("provider_call_count}/${callLimit}", self.html)
        self.assertIn("recovery_attempt_count", self.html)
        self.assertNotIn("recovery_metadata", self.html)
        self.assertIn("Cancellation is best-effort", self.html)

    def test_stale_poll_responses_are_ignored_after_story_switch(self):
        self.assertIn("storyId !== String(this.selectedStoryId) || jobId !== this.generationJob?.id", self.html)
        self.assertIn("if (storyId !== String(this.selectedStoryId) || jobId !== this.generationJob?.id) return;", self.html)
        self.assertIn("async loadGenerationDraft(expectedStoryId", self.html)


if __name__ == "__main__":
    unittest.main()
