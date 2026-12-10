"""Self-correction and one-line story design."""

import json
import unittest
from types import SimpleNamespace

from ai_novel.schemas.generation import SectionArtifact
from ai_novel.services.autostory import design_story
from ai_novel.services.generation.pipeline import (
    _polish_stock_phrases,
    _repair_sections,
    _soften_ending_opinion,
    sections_for_target,
)
from ai_novel.schemas.generation import ValidationFinding

LONG = "The old guard walked slowly across the wet stone yard toward the iron gate."


def _section(text, order=0):
    return SectionArtifact(order=order, heading=f"h{order}", text=text)


def _invoke(reply, calls):
    async def invoke(role, **kwargs):
        calls.append((role, kwargs["max_tokens"]))
        return SimpleNamespace(text=reply)

    return invoke


class SelfCorrectionTests(unittest.IsolatedAsyncioTestCase):
    async def test_only_the_cliched_sentence_is_rewritten(self):
        sections = [_section("Mira waited. Her breath hitched at the sound.\n\nShe left.")]
        calls = []
        self.assertTrue(await _polish_stock_phrases(_invoke("1. She froze at the sound.", calls), sections))
        self.assertEqual(sections[0].text, "Mira waited. She froze at the sound.\n\nShe left.")
        self.assertEqual(calls, [("reviser", 180)])

    async def test_clean_prose_costs_nothing_and_bad_replies_are_ignored(self):
        calls = []
        self.assertFalse(await _polish_stock_phrases(_invoke("x", calls), [_section("She left.")]))
        self.assertEqual(calls, [])
        sections = [_section("Her breath hitched at the sound.")]
        self.assertFalse(await _polish_stock_phrases(_invoke("Sure thing!", calls), sections))

    def test_a_disliked_cliffhanger_does_not_block_but_a_cut_off_line_does(self):
        finding = ValidationFinding(
            severity="blocking", category="structure", code="structure.incomplete_ending",
            message="ends abruptly", blocking=True,
        )
        self.assertFalse(_soften_ending_opinion([finding], "He fell.")[0].blocking)
        self.assertTrue(_soften_ending_opinion([finding], "He fell and")[0].blocking)

    def test_short_chapters_use_few_sections(self):
        self.assertEqual([sections_for_target(words, 6) for words in (500, 2000, 6000)], [1, 3, 6])

    def test_repeats_and_a_cut_off_ending_are_repaired_for_free(self):
        sections = [_section(LONG), _section(f"{LONG} She ran. And then the", 1)]
        fixed = _repair_sections(sections, ())
        self.assertEqual(fixed, {"structure.duplicated_passage", "structure.incomplete_ending"})
        self.assertEqual(sections[1].text, "She ran.")


class DesignStoryTests(unittest.IsolatedAsyncioTestCase):
    async def test_loose_model_output_becomes_a_valid_specification(self):
        class Transport:
            async def complete(self, role, **kwargs):
                return SimpleNamespace(text=json.dumps(
                    {"title": "T", "premise": "P", "themes": "power", "tone": ["dark", "wry"], "junk": 1}
                ))

        data = await design_story(Transport(), "", 2000)
        self.assertEqual((data["themes"], data["tone"], data["target_chapter_words"]), (["power"], "dark; wry", 2000))
        self.assertNotIn("junk", data)
        self.assertNotIn("custom_instructions", data)


if __name__ == "__main__":
    unittest.main()
