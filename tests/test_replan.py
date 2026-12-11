import asyncio
import json
import unittest
from types import SimpleNamespace

from ai_novel.schemas.generation import ChapterContract, SectionArtifact
from ai_novel.services.generation.pipeline import _replan_remaining

CONTRACT = ChapterContract(
    target_word_count=3000,
    required_beats=["Standoff begins", "Agents attack", "Kaelen escapes", "Kaelen hides"],
    sections=["The standoff", "The escape", "The hiding place"],
    section_outlines=[{"end": "agents attack"}, {"end": "he escapes"}, {"end": "he hides"}],
)
WRITTEN = [SectionArtifact(order=0, heading="The standoff", text="He fled through the passage.")]


def invoker(reply):
    async def invoke(role, **kwargs):
        assert role == "brain"
        return SimpleNamespace(text=reply)
    return invoke


class ReplanTests(unittest.TestCase):
    def test_remaining_sections_are_replaced(self):
        reply = json.dumps({
            "sections": ["He counts his wounds", "He sets a trap"],
            "required_beats": ["Counts wounds", "Finds water", "Sets trap", "Waits"],
            "section_outlines": [{"start": "a", "end": "b"}, {"start": "c", "end": "d"}],
        })
        new = asyncio.run(_replan_remaining(invoker(reply), CONTRACT, WRITTEN))
        self.assertEqual(new.sections, ["The standoff", "He counts his wounds", "He sets a trap"])
        self.assertEqual(new.section_outlines[0], {"end": "agents attack"})
        self.assertEqual(new.section_outlines[2], {"start": "c", "end": "d"})
        self.assertIn("Sets trap", new.required_beats)

    def test_a_bad_reply_keeps_the_plan(self):
        for reply in ("not json", json.dumps({"sections": ["one"], "required_beats": ["x"], "section_outlines": [{}]})):
            self.assertIs(asyncio.run(_replan_remaining(invoker(reply), CONTRACT, WRITTEN)), CONTRACT)

    def test_outlines_inside_the_section_entries_are_used(self):
        reply = json.dumps({
            "sections": [{"heading": "He counts", "outline": {"end": "b"}}, {"heading": "He waits", "outline": {"end": "d"}}],
            "required_beats": ["a", "b", "c", "d"],
        })
        new = asyncio.run(_replan_remaining(invoker(reply), CONTRACT, WRITTEN))
        self.assertEqual(new.sections[1:], ["He counts", "He waits"])
        self.assertEqual(new.section_outlines[2], {"end": "d"})

    def test_a_finding_may_name_a_long_heading(self):
        from ai_novel.schemas.generation import ValidationFinding
        finding = ValidationFinding(severity="info", category="output", code="x", message="m", location="h" * 600, blocking=False)
        self.assertEqual(len(finding.location), 600)
