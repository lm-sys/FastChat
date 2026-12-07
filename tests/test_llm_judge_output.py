import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from fastchat.llm_judge._output import append_jsonl


class JudgeOutputTest(unittest.TestCase):
    def test_append_to_bare_filename(self):
        with TemporaryDirectory() as directory:
            previous_directory = Path.cwd()
            try:
                os.chdir(directory)
                append_jsonl("answers.jsonl", {"question_id": 3})
                append_jsonl("answers.jsonl", {"question_id": 8})
                rows = Path("answers.jsonl").read_text(encoding="utf-8").splitlines()
                self.assertEqual(
                    [json.loads(row) for row in rows],
                    [{"question_id": 3}, {"question_id": 8}],
                )
            finally:
                os.chdir(previous_directory)

    def test_create_missing_parent_directories(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "bench" / "model" / "answers.jsonl"
            append_jsonl(str(path), {"answer": "سلام"})
            self.assertEqual(
                json.loads(path.read_text(encoding="utf-8")), {"answer": "سلام"}
            )
