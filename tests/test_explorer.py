"""Check the pairs and post hoc training-loss boundary in the offline explorer."""

import csv
import json
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class ExplorerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        page = (ROOT / "docs/index.html").read_text(encoding="utf-8")
        cls.runs = json.loads(re.search(r"^const runs = (.*);$", page, re.MULTILINE).group(1))

    def test_paired_losses_match_trial_keys(self):
        with (ROOT / "results/replication.csv").open(encoding="utf-8", newline="") as stream:
            trials = {
                (
                    r["grid"],
                    int(r["dataset_seed"]),
                    int(r["training_seed"]),
                    float(r["rate"]),
                    r["initializer"],
                ): (float(r["test_loss"]), float(r["train_loss"]))
                for r in csv.DictReader(stream)
            }
        for name, run in self.runs.items():
            grid = "replication" if name in ("replication", "half") else "original"
            fixed = "normal_0.1" if name == "larger" else "normal"
            self.assertEqual(len({(d, s) for d, s, *_ in run["rows"]}), 300)
            for d, s, f_test, g_test, f_train, g_train in run["rows"]:
                key = (grid, d, s, run["rate"])
                self.assertEqual((f_test, f_train), trials[*key, fixed])
                self.assertEqual((g_test, g_train), trials[*key, "glorot"])

    def test_high_training_loss_matches_largest_glorot_wins(self):
        # This separation is an observation about the stored data, not a condition of rendering.
        counts = {"replication": 35, "half": 140, "original": 73, "larger": 50}
        self.assertEqual(self.runs.keys(), counts.keys())
        for name, count in counts.items():
            with self.subTest(name=name):
                rows = self.runs[name]["rows"]
                self.assertTrue(all(glorot_train <= 0.20 for *_, glorot_train in rows))
                high = [f - g for _, _, f, g, train, _ in rows if train > 0.20]
                other = [f - g for _, _, f, g, train, _ in rows if train <= 0.20]
                self.assertEqual((len(high), len(other)), (count, 300 - count))
                self.assertGreater(min(high), max(0, max(other)))
