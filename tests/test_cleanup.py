import unittest

from ai_novel.services.generation.pipeline import _strip_closers, _strip_copied_notes, _wrong_tense


class CleanupTests(unittest.TestCase):
    def test_planning_note_sentence_is_dropped(self):
        notes = {"start": "Kaelen enters the dark, damp catacombs beneath the slums at night"}
        text = "Kaelen enters the dark, damp catacombs beneath the slums at night. Water dripped."
        self.assertEqual(_strip_copied_notes(text, notes), "Water dripped.")

    def test_trailing_closers_are_dropped_but_speech_stays(self):
        text = (
            "He shut the book.\n\n\"My destiny,\" he said.\n\n"
            "The path ahead was uncertain.\n\nHe was ready to embrace his destiny."
        )
        self.assertEqual(_strip_closers(text), "He shut the book.\n\n\"My destiny,\" he said.")

    def test_a_single_paragraph_is_never_emptied(self):
        self.assertEqual(_strip_closers("The road ahead was long."), "The road ahead was long.")

    def test_present_tense_section_is_spotted(self):
        present = "He grips the book. He steps out. He asks a question. He smiles. He waits. She draws her sword."
        past = "He gripped the book. He stepped out. He asked a question. He smiled. He waited."
        self.assertTrue(_wrong_tense(present, None))
        self.assertFalse(_wrong_tense(past, "past"))
        self.assertFalse(_wrong_tense(present, "present"))

    def test_fear_the_name_closer_is_dropped(self):
        text = "He walked on.\n\nSoon, everyone would learn to fear the name Kaelen."
        self.assertEqual(_strip_closers(text), "He walked on.")
