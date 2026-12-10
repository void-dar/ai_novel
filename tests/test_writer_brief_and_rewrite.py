"""Compact writer brief, previous-chapter continuity, and passage rewriting."""

import json
import unittest
from dataclasses import replace

from ai_novel.llm.openrouter import CompletionMetadata, CompletionResult
from ai_novel.services.generation.context import AcceptedChapter, ContextBundle, StoryEntity
from ai_novel.services.generation.prompts import (
    build_write_section_prompt,
    relevant_cards,
    section_beats,
)
from ai_novel.services.rewrite import IncompleteRewrite, rewrite_passage


def _context() -> ContextBundle:
    return ContextBundle(
        story_id=1,
        story_name="S",
        specification_id=1,
        specification={"pov": "first person", "tense": "past"},
        chapters=(
            AcceptedChapter(1, 1, "One", "Old summary.", "OLDTEXT"),
            AcceptedChapter(2, 2, "Two", "New summary.", "opening\n" + "x" * 3000 + "\nthe last line."),
        ),
        entities=(
            StoryEntity("character", 1, {"name": "Xan Vale", "role": "MC"}),
            StoryEntity("character", 2, {"name": "Mira Stone"}),
            StoryEntity("location", 3, {"name": "Ashport"}),
        ),
        appearances=(),
        chunks=(),
        sources=(),
    )


class WriterBriefTests(unittest.TestCase):
    def test_beats_are_split_in_order_without_loss_or_repeats(self):
        beats = ["a", "b", "c", "d", "e"]
        split = [section_beats(beats, 3, order) for order in range(3)]
        self.assertEqual([beat for part in split for beat in part], beats)

    def test_cards_cover_the_protagonist_and_only_named_entities(self):
        names = [card["name"] for card in relevant_cards(_context(), "Mira waits at the gate")]
        self.assertEqual(names, ["Xan Vale", "Mira Stone"])

    def test_writer_sees_the_end_of_the_previous_chapter_and_the_voice(self):
        prompt = build_write_section_prompt(
            _context(), {}, {"sections": ["Arrival"], "required_beats": ["arrive"]},
            section={"order": 0, "heading": "Arrival"},
        )
        self.assertIn("the last line.", prompt.user)
        self.assertNotIn("OLDTEXT", prompt.user)
        self.assertNotIn("opening", prompt.user.split("previous_chapter_ending")[1][:50])
        self.assertIn("Tense: past.", prompt.user)
        self.assertLess(len(prompt.user), 8_000)


class _Transport:
    def __init__(self, finish_reason="stop"):
        self.finish_reason = finish_reason

    async def complete(self, role, **kwargs):
        self.role, self.kwargs = role, kwargs
        metadata = CompletionMetadata("m", None, None, None, None, self.finish_reason, 0.001)
        return CompletionResult(" Better. ", metadata)


class RewriteTests(unittest.IsolatedAsyncioTestCase):
    async def test_rewrite_uses_the_prose_model_and_returns_cost(self):
        transport = _Transport()
        text, cost = await rewrite_passage(
            transport, passage="Bad prose.", preset="tighten", specification={"tense": "past"}
        )
        self.assertEqual((text, cost, transport.role), ("Better.", 0.001, "writer"))
        self.assertEqual(json.loads(transport.kwargs["user_prompt"])["story_voice"], {"tense": "past"})

    async def test_cut_off_rewrite_is_rejected(self):
        with self.assertRaises(IncompleteRewrite):
            await rewrite_passage(_Transport("length"), passage="Bad.", preset="tighten")


if __name__ == "__main__":
    unittest.main()
