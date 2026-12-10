"""Cases where a team comparison changes its scientific conclusion."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mil import behavior, project
from mil.api import request
from mil.catalog import Catalog
from mil.cli import build_parser


class TeamRecordsCase(unittest.TestCase):
    def labels(self):
        # Only two of five are correct, but the correct answer wins the plurality.
        return [{"task": t, "member": m, "answer": a, "expected": "A"}
                for t, answers in [("win", "AABCD"), ("tie", "AABBC")]
                for m, a in enumerate(answers)]

    def binary_rows(self):
        return [{"task": t, "member": m, "outcome": int(m == 0), "arrangement": "independent", "tokens": 2}
                for t in range(4) for m in range(3)]

    def test_multiclass_votes_need_answers_and_count_ties(self):
        result = behavior.team(self.labels(), prediction="answer", target="expected", draws=50)
        self.assertEqual(result["joined"]["plurality"]["rate"], 0.75)
        self.assertEqual(result["one_member"], 0.4)
        self.assertNotIn("majority", result["joined"])
        rows = [{"task": 0, "member": i, "outcome": int(i < 2)} for i in range(5)]
        with self.assertRaisesRegex(ValueError, "two-answer"):
            behavior.team(rows)
        self.assertEqual(behavior.team(rows, binary=True, draws=50)["joined"]["majority"]["rate"], 0)

    def test_duplicate_and_missing_members_are_not_silently_used(self):
        rows = self.binary_rows()
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            behavior.team(rows + [rows[0]], binary=True, draws=50)
        result = behavior.team(rows[:-1], binary=True, draws=50)
        self.assertEqual(result["tasks"], 3)
        self.assertEqual(result["coverage"]["excluded_from_independent"], ["3"])
        after = {"task": 0, "member": 0, "outcome": 1, "arrangement": "team", "tokens": 5}
        partial = behavior.team(rows + [after], arrangement="arrangement", binary=True, draws=50)
        self.assertNotIn("gain_from_exchange", partial)
        self.assertEqual(partial["coverage"]["team"]["excluded_tasks"], ["0"])

    def test_following_the_best_member_is_not_an_exchange_gain(self):
        rows = self.binary_rows() + [{"task": t, "outcome": 1, "arrangement": "team"} for t in range(4)]
        result = behavior.team(rows, arrangement="arrangement", binary=True, baseline="best_on_other_tasks", draws=50)
        self.assertEqual(result["gain_from_exchange"]["difference"], 0)
        self.assertEqual(result["gain_from_exchange"]["baseline"], "best_on_other_tasks")
        self.assertEqual(result["team_against_joined"]["majority"]["difference"], 1)
        for fold in result["selection_folds"]:
            self.assertFalse(set(fold["select_on"]) & set(fold["evaluate_on"]))

    def test_costs_follow_the_same_tasks_as_each_comparison(self):
        rows = self.binary_rows()
        rows[0]["tokens"] = 100
        rows += [{"task": 1, "outcome": 1, "arrangement": "team", "tokens": 10},
                 {"task": 1, "outcome": 0, "arrangement": "single", "tokens": 10}]
        result = behavior.team(rows, arrangement="arrangement", binary=True, cost="tokens", draws=50)
        self.assertEqual(result["cost"]["team_against_joined"],
                         {"tasks": ["1"], "mean_total": {"team": 10, "independent": 6}})
        self.assertEqual(result["team_against_single"]["units"], 1)
        del rows[-1]["tokens"]
        with self.assertRaisesRegex(ValueError, "Missing cost"):
            behavior.team(rows, arrangement="arrangement", binary=True, cost="tokens", draws=50)

    def test_outcomes_targets_and_final_answers_are_unambiguous(self):
        for invalid in (float("nan"), float("inf"), 0.3, -1):
            with self.subTest(outcome=invalid), self.assertRaises(ValueError):
                behavior.team([{"task": 0, "member": m, "outcome": invalid} for m in range(2)], binary=True)
        rows = self.labels()
        rows[0]["expected"] = "B"
        with self.assertRaisesRegex(ValueError, "Conflicting targets"):
            behavior.team(rows, prediction="answer", target="expected")
        rows = self.binary_rows() + [{"task": 0, "outcome": 1, "arrangement": "team"},
                                     {"task": 0, "member": 0, "outcome": 1, "arrangement": "team"}]
        with self.assertRaisesRegex(ValueError, "mixes"):
            behavior.team(rows, arrangement="arrangement", binary=True)

    def test_cli_and_api_carry_the_answer_fields(self):
        args = build_parser().parse_args(["behavior", "team", "--prediction", "answer", "--target", "expected",
                                         "--baseline", "plurality", "--records", "runs.jsonl"])
        self.assertEqual((args.prediction, args.target, args.baseline), ("answer", "expected", "plurality"))
        result = request({"action": "behavior", "step": "team", "records": self.labels(),
                          "prediction": "answer", "target": "expected"})
        self.assertEqual(result["joined"]["plurality"]["rate"], 0.75)


class TeamProjectCase(unittest.TestCase):
    def test_rewriting_the_state_page_keeps_the_project_mode(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            project.create(root, "Team", mode="team")
            (root / "state.md").write_text("# Current result\nA new explanation.\n", encoding="utf-8")
            result = project.resume(root, Catalog())
            self.assertEqual(result["mode"], "team")
            self.assertIn("process-11", [r["id"] for r in result["rules"]])
            project.create(root, "Team")
            self.assertEqual(json.loads((root / "project.json").read_text())["mode"], "team")

    def test_an_existing_team_project_can_still_resume(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "brief.md").write_text("Question", encoding="utf-8")
            (root / "state.md").write_text("Several agents work on the project through this page. Old wording.", encoding="utf-8")
            self.assertEqual(project.resume(root, Catalog())["mode"], "team")


if __name__ == "__main__":
    unittest.main()
