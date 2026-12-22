import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from fastchat.llm_judge.show_result import display_result_pairwise


class PairwiseResultsTest(unittest.TestCase):
    def results(self, selected, baseline=None):
        rows = [
            ("candidate", "baseline", "model_1"),
            ("baseline", "candidate", "model_1"),
            ("opponent", "candidate", "tie"),
        ]
        with TemporaryDirectory() as directory:
            source = Path(directory) / "judgments.jsonl"
            with source.open("w", encoding="utf-8") as output:
                for left, right, winner in rows:
                    row = dict(
                        model_1=left, model_2=right, g1_winner=winner, g2_winner=winner
                    )
                    print(json.dumps(row), file=output)

            args = argparse.Namespace(
                input_file=source, baseline_model=baseline, model_list=[selected]
            )
            with patch("fastchat.llm_judge.show_result.print") as display:
                display_result_pairwise(args)
            return display.call_args[0][0]

    def test_model_filter_preserves_scores_in_both_positions(self):
        for baseline, ties in [("baseline", 0), (None, 1)]:
            with self.subTest(baseline=baseline):
                results = self.results("candidate", baseline)
                self.assertEqual(results.index.tolist(), ["candidate"])
                row = results.loc["candidate"]
                self.assertEqual((row.win, row.loss, row.tie), (1, 1, ties))
                self.assertEqual(row.win_rate_adjusted, 0.5)

    def test_model_filter_with_no_matching_judgments(self):
        self.assertTrue(self.results("missing").empty)


if __name__ == "__main__":
    unittest.main()
