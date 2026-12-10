import unittest

from ai_novel.services.generation.pipeline import _strip_closers, _strip_copied_notes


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
