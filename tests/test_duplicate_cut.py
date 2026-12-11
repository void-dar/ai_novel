import asyncio
import json
import unittest
from types import SimpleNamespace

from ai_novel.schemas.generation import SectionArtifact
from ai_novel.services.generation.pipeline import _cut_duplicate

TEXT = "He walked in.\n\nHe asked the price.\n\nHe walked in again.\n\nHe left with the ring and went home to sleep."


def cut(reply):
    sections = [SectionArtifact(order=0, heading="a", text=TEXT)]

    async def invoke(role, **kwargs):
        return SimpleNamespace(text=reply)

    done = asyncio.run(_cut_duplicate(invoke, sections, [SimpleNamespace(message="twice")]))
    return done, sections[0].text


class DuplicateCutTests(unittest.TestCase):
    def test_the_repeat_is_deleted(self):
        done, text = cut(json.dumps({"first": 2, "last": 2}))
        self.assertTrue(done)
        self.assertNotIn("again", text)

    def test_a_cut_that_is_too_big_or_nonsense_changes_nothing(self):
        for reply in (json.dumps({"first": 0, "last": 3}), json.dumps({"first": 9, "last": 9}), "no"):
            self.assertEqual(cut(reply), (False, TEXT))
