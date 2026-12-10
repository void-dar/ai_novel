import asyncio
import io
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from alembic.config import Config
from alembic.script import ScriptDirectory
from alembic.script.revision import Revision, RevisionMap

from ai_novel import cli


class CliTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        config = Config()
        config.set_main_option(
            "script_location", str(Path(__file__).parents[1] / "migrations")
        )
        cls.migration_scripts = ScriptDirectory.from_config(config)

    def test_seed_command_reports_creation_or_update(self):
        output = io.StringIO()
        with patch("ai_novel.cli._seed_legacy_story", return_value=True):
            with redirect_stdout(output):
                result = asyncio.run(cli._run_command("seed-legacy-story"))

        self.assertEqual(result, 0)
        self.assertEqual(
            output.getvalue().strip(),
            "Created or updated Existing Novel workspace/specification.",
        )

    def test_migration_check_accepts_required_revision_and_descendants(self):
        self.assertTrue(
            cli._revision_is_applied(
                cli.MIGRATION_REVISION,
                [cli.MIGRATION_REVISION],
                self.migration_scripts,
            )
        )
        self.assertTrue(
            cli._revision_is_applied(
                "0002_autonomous_generation",
                ["0003_generation_reranker_budget"],
                self.migration_scripts,
            )
        )
        self.assertTrue(
            cli._revision_is_applied(
                cli.MIGRATION_REVISION,
                ["0003_generation_reranker_budget"],
                self.migration_scripts,
            )
        )

    def test_migration_check_rejects_older_unrelated_and_unmigrated_revisions(self):
        required_revision = "0002_autonomous_generation"
        for current_revisions in (
            ["0001_story_foundation"],
            ["unrelated_revision"],
            [],
        ):
            with self.subTest(current_revisions=current_revisions):
                self.assertFalse(
                    cli._revision_is_applied(
                        required_revision,
                        current_revisions,
                        self.migration_scripts,
                    )
                )

    def test_migration_check_traverses_synthetic_merge_parents(self):
        revisions = (
            Revision("root", None),
            Revision("required", "root"),
            Revision("unrelated", "root"),
            Revision("merge", ("unrelated", "required")),
        )
        revision_map = RevisionMap(lambda: iter(revisions))

        self.assertTrue(
            cli._revision_is_applied("required", ["merge"], revision_map)
        )
        self.assertFalse(
            cli._revision_is_applied("required", ["unrelated"], revision_map)
        )


if __name__ == "__main__":
    unittest.main()
