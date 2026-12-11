import asyncio
import json
import unittest
from types import SimpleNamespace

from ai_novel.schemas.generation import SectionArtifact
from ai_novel.services.generation.pipeline import _fix_slips

HISTORY = "Her face was sharp, framed by dark hair pulled into a tight bun."


def run(fixes, text, accept=True):
    sections = [SectionArtifact(order=0, heading="a", text=text)]
    context = SimpleNamespace(entities=(), full_chapters=((1, HISTORY),))

    async def invoke(role, **kwargs):
        if "You judge" in kwargs["system_prompt"]:
            return SimpleNamespace(text=json.dumps({"verdicts": [{"number": 0, "accept": accept}]}))
        return SimpleNamespace(text=json.dumps({"fixes": fixes}) if isinstance(fixes, list) else fixes)

    count = asyncio.run(_fix_slips(invoke, context, sections))
    return count, sections[0].text


WRONG, RIGHT = "Her silver hair caught the light.", "Her dark hair caught the light."


class SlipTests(unittest.TestCase):
    def test_a_proven_contradiction_is_corrected(self):
        fix = {"kind": "contradiction", "wrong": WRONG, "right": RIGHT, "evidence": "framed by dark hair"}
        self.assertEqual(run([fix], f"He looked up. {WRONG}"), (1, f"He looked up. {RIGHT}"))

    def test_a_rejected_correction_is_not_applied(self):
        fix = {"kind": "contradiction", "wrong": WRONG, "right": RIGHT, "evidence": "framed by dark hair"}
        self.assertEqual(run([fix], WRONG, accept=False), (0, WRONG))

    def test_an_unproven_claim_is_ignored(self):
        fix = {"kind": "contradiction", "wrong": WRONG, "right": RIGHT, "evidence": "she was always blonde"}
        self.assertEqual(run([fix], WRONG), (0, WRONG))

    def test_a_typo_fix_may_not_rewrite_the_sentence(self):
        fix = {"kind": "typo", "wrong": WRONG, "right": "Nobody could see her face now."}
        self.assertEqual(run([fix], WRONG), (0, WRONG))

    def test_a_repeated_sentence_or_bad_reply_changes_nothing(self):
        fix = {"kind": "contradiction", "wrong": WRONG, "right": RIGHT, "evidence": "framed by dark hair"}
        self.assertEqual(run([fix], f"{WRONG} {WRONG}")[0], 0)
        self.assertEqual(run("not json", WRONG), (0, WRONG))

    def test_a_garbled_reply_is_asked_for_again(self):
        fix = {"kind": "contradiction", "wrong": WRONG, "right": RIGHT, "evidence": "framed by dark hair"}
        replies = iter(["{cut off", json.dumps({"fixes": [fix]}), json.dumps({"verdicts": [{"number": 0, "accept": True}]})])
        sections = [SectionArtifact(order=0, heading="a", text=WRONG)]

        async def invoke(role, **kwargs):
            return SimpleNamespace(text=next(replies))

        context = SimpleNamespace(entities=(), full_chapters=((1, HISTORY),))
        self.assertEqual(asyncio.run(_fix_slips(invoke, context, sections)), 1)
