import unittest
from types import SimpleNamespace

from ai_novel.services.generation.prompts import _planning_specification


class ProtagonistExampleTests(unittest.TestCase):
    def test_the_planner_never_sees_the_example(self):
        context = SimpleNamespace(specification={"title": "A", "protagonist_example": "He lies."})
        self.assertEqual(_planning_specification(context), {"title": "A"})
