import os
from pathlib import Path
import subprocess
import sys
import threading
import unittest
from unittest.mock import patch


class LlmImportTests(unittest.TestCase):
    def test_importing_application_does_not_load_embedding_model(self):
        project_root = Path(__file__).parents[2]
        environment = os.environ.copy()
        environment["PYTHONPATH"] = str(project_root)

        result = subprocess.run(
            [
                sys.executable,
                "-c",
                "import ai_novel.main; "
                "import ai_novel.llm.mistra as mistra; "
                "assert mistra.model is None",
            ],
            cwd=project_root / "ai_novel",
            env=environment,
            capture_output=True,
            text=True,
            timeout=15,
        )

        self.assertEqual(result.returncode, 0, result.stderr)

    def test_embedding_model_load_and_encode_run_in_worker_thread(self):
        import asyncio

        from ai_novel.llm import mistra

        caller_thread = threading.get_ident()
        worker_threads = []

        class _Model:
            def encode(self, _prompt):
                worker_threads.append(threading.get_ident())

                class _Vector:
                    def tolist(self):
                        return [1.0]

                return _Vector()

        def get_model():
            worker_threads.append(threading.get_ident())
            return _Model()

        with patch.object(mistra, "_get_embedding_model", side_effect=get_model):
            result = asyncio.run(mistra.generate_embedding("query"))

        self.assertEqual(result, [1.0])
        self.assertEqual(len(worker_threads), 2)
        self.assertTrue(all(thread_id != caller_thread for thread_id in worker_threads))


if __name__ == "__main__":
    unittest.main()
