import asyncio
import json
import unittest
from types import SimpleNamespace

from ai_novel.services.generation.context import ContextBundle
from ai_novel.services.generation.pipeline import _update_relationships
from ai_novel.services.generation.prompts import build_write_section_prompt
from ai_novel.services.generation.relationships import choices, describe, merge_relationships

OLD = {"from": "Kaelen", "to": "Sable", "trust": 2, "desire": 5, "fear": 0, "loyalty": 0, "control": 1, "feels": "Curious."}


def bundle(**extra):
    values = dict(
        story_id=1, story_name="x", specification_id=1, specification={}, chapters=(), entities=(),
        appearances=(), chunks=(), sources=(),
    )
    return ContextBundle(**{**values, **extra})


class RelationshipTests(unittest.TestCase):
    def test_one_chapter_only_nudges_a_known_pair(self):
        new = merge_relationships([OLD], [{"from": "kaelen", "to": "SABLE", "desire": 10, "trust": 1}], 3)
        self.assertEqual(len(new), 1)
        self.assertEqual((new[0]["desire"], new[0]["trust"], new[0]["feels"], new[0]["chapter"]), (9, 1, "Curious.", 3))

    def test_junk_is_ignored_and_ended_pairs_go(self):
        self.assertEqual(merge_relationships([OLD], ["x", {"from": "A"}, {"from": "B", "to": "b"}])[0]["feels"], "Curious.")
        self.assertEqual(merge_relationships([OLD], [{"from": "Kaelen", "to": "Sable", "ended": True}]), [])

    def test_a_bad_reply_keeps_the_index(self):
        async def invoke(role, **kwargs):
            return SimpleNamespace(text="nope")

        self.assertEqual(asyncio.run(_update_relationships(invoke, bundle(relationships=(OLD,)), "text")), [OLD])

    def test_the_writer_sees_only_people_in_the_scene(self):
        person = lambda i, name: SimpleNamespace(entity_type="character", id=i, fields={"name": name})
        other = {**OLD, "to": "Dross", "feels": "Unseen."}
        context = bundle(relationships=(OLD, other), entities=(person(1, "Kaelen"), person(2, "Sable"), person(3, "Dross")))
        user = build_write_section_prompt(
            context, {}, {"sections": ["Kaelen meets Sable"]},
            section={"order": 0, "heading": "Kaelen meets Sable", "target_words": 600},
        ).user
        self.assertIn("Curious.", user)
        self.assertNotIn("Unseen.", user)

    def test_hatred_spreads_to_what_it_touches(self):
        old = {"from": "Sable", "to": "Kaelen", "trust": 6, "affection": 5, "loyalty": 6, "hatred": 0}
        new = merge_relationships([old], [{"from": "Sable", "to": "Kaelen", "hatred": 4}])[0]
        self.assertEqual((new["trust"], new["affection"], new["loyalty"]), (4, 3, 4))

    def test_fear_hands_the_feared_person_control(self):
        old = [{"from": "Sable", "to": "Kaelen", "fear": 2}, {"from": "Kaelen", "to": "Sable", "control": 3}]
        new = merge_relationships(old, [{"from": "Sable", "to": "Kaelen", "fear": 6}])
        self.assertEqual([r["control"] for r in new if r["from"] == "Kaelen"], [4])

    def test_personality_moves_the_bar(self):
        entry = {"from": "A", "to": "B", "desire": 4, "loyalty": 6, "affection": 2}
        saint = choices(entry, {"lust": 2, "ruthlessness": 1, "honor": 9})["would"]
        rogue = choices(entry, {"lust": 9, "ruthlessness": 9, "ambition": 9, "honor": 1, "possessiveness": 9})["would"]
        self.assertFalse(any("sell them out" in x or "seduce" in x for x in saint))
        self.assertTrue(any("seduce" in x for x in rogue))
        self.assertTrue(any("sell them out" in x and "alive" in x for x in rogue))

    def test_a_wanted_person_is_not_killed(self):
        entry = {"from": "A", "to": "B", "desire": 8, "hatred": 9}
        self.assertFalse(any(x.startswith("kill") for x in choices(entry, {"ruthlessness": 9, "possessiveness": 9})["would"]))

    def test_a_minor_is_never_pursued(self):
        entry = {"from": "A", "to": "B", "desire": 9}
        pursued = lambda age: any("seduce" in x or "depending" in x for x in choices(entry, None, {"a": 26, "b": age})["would"])
        self.assertTrue(pursued(19))
        self.assertFalse(pursued(16))

    def test_personality_is_set_once_and_described(self):
        index = merge_relationships([OLD], [{"character": "Kaelen", "personality": {"lust": 8}}])
        index = merge_relationships(index, [{"character": "Kaelen", "personality": {"lust": 1, "honor": 2}}])
        self.assertEqual(describe(index)[0]["personality"], {"lust": 8, "honor": 2})

    def test_ordinary_people_do_not_betray_strangers(self):
        entry = {"from": "A", "to": "B"}
        self.assertEqual(choices(entry, {"honor": 5})["would"], [])

    def test_memories_pile_up_and_stay_bounded(self):
        index = [OLD]
        for number in range(1, 7):
            index = merge_relationships(index, [{"from": "Kaelen", "to": "Sable", "memory": f"event {number}"}], number)
        self.assertEqual([m["event"] for m in index[0]["memories"]], ["event 3", "event 4", "event 5", "event 6"])

    def test_crossing_a_line_is_flagged_for_one_chapter(self):
        old = {"from": "Kaelen", "to": "Sable", "desire": 4}
        index = merge_relationships([old], [{"from": "Kaelen", "to": "Sable", "desire": 7}], 3)
        self.assertTrue(any("seduce" in x for x in index[0]["tipped"]))
        self.assertNotIn("tipped", merge_relationships(index, [], 4)[0])

    def test_rivals_come_to_hate_each_other(self):
        old = [{"from": "Lyra", "to": "Kaelen", "desire": 6}, {"from": "Sable", "to": "Kaelen", "desire": 5}]
        index = merge_relationships(old, [{"from": "Sable", "to": "Kaelen", "desire": 6}], 4)
        hate = {(r["from"], r["to"]): r["hatred"] for r in index}
        self.assertEqual((hate[("Lyra", "Sable")], hate[("Sable", "Lyra")]), (1, 1))
