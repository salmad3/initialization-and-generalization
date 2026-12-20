"""Check the post hoc findings against paired measurements and the replay report."""

import json
import unittest
from copy import deepcopy
from pathlib import Path

import numpy as np

from initlab import analyze, sensitivity

ROOT = Path(__file__).resolve().parents[1] / "results"


class SensitivityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.saved = json.loads((ROOT / "sensitivity.json").read_text(encoding="utf-8"))
        cls.trials = analyze.replication_records(ROOT)
        cls.records, cls.refits = analyze.sweep_records(ROOT)

    def test_largest_gaps_match_by_pair_and_never_crossed_is_distinct(self):
        gaps, high, never = {}, set(), set()
        for (*key, method), trial in self.trials.items():
            if key[0] != "replication" or key[-1] != "0.8" or method != "normal":
                continue
            pair = tuple(key[1:3])
            control = self.trials[(*key, "glorot")]
            gaps[pair] = float(trial["test_loss"]) - float(control["test_loss"])
            if float(trial["train_loss"]) > 0.20:
                high.add(pair)
            if not trial["first_below"]:
                never.add(pair)
        self.assertEqual((len(gaps), len(high), len(never)), (300, 35, 47))
        self.assertTrue(high < never)
        self.assertEqual(high, set(sorted(gaps, key=gaps.get, reverse=True)[:35]))
        self.assertEqual(len({d for d, _ in high}), 6)
        rows = sensitivity.replication(self.trials, 0.8)
        group = rows["final_training_loss_above_0.20"]
        self.assertTrue(group["exact_largest_gaps"])
        self.assertGreater(group["min_gap"], group["other_max_gap"])
        self.assertAlmostEqual(group["mean_gap"], 0.14799921)
        self.assertAlmostEqual(group["other_mean_gap"], -0.00794205)
        self.assertAlmostEqual(
            group["contribution"] + group["other_contribution"], rows["mean_gap"]
        )
        influence = rows["largest_two_dataset_means"]
        self.assertEqual(set(influence["by_seed"]), {"30019", "30029"})
        self.assertAlmostEqual(influence["share_of_net_gap"], 0.95401139)
        self.assertAlmostEqual(influence["mean_gap_without_both"], 0.00050511)

    def test_win_intervals_resampling_datasets(self):
        for rate, wins, bounds in [(0.8, 192, (162, 220)), (0.4, 106, (69, 145))]:
            rows = sensitivity.replication(self.trials, rate)
            self.assertEqual(rows["wins"], wins)
            np.testing.assert_allclose(
                rows["dataset_interval_win_fraction"], np.array(bounds) / 300
            )

    def test_omit_whole_seed_or_split_including_ties(self):
        # Removing either small column ties the counts. Removing the last removes the reversal.
        example = np.array([[-1, -1, 5], [-1, -1, 5]])
        self.assertEqual(sensitivity.changes(example)["retained_omitting_one_seed"], 0)
        self.assertEqual(sensitivity.changes(example)["retained_omitting_one_split"], 2)
        expected = {
            "digits/tanh/3/momentum": (0, 8),
            "digits/relu/1/sgd": (2, 7),
            "digits/relu/1/momentum": (2, 5),
            "wine/tanh/1/adam": (5, 3),
        }
        self.assertEqual(self.saved["reversals"].keys(), expected.keys())
        for name, counts in expected.items():
            cell = name.split("/")
            fixed = sensitivity.matrix(self.records, cell, "normal")
            control = sensitivity.matrix(self.records, cell, "glorot")
            result = sensitivity.changes(fixed - control)
            self.assertEqual(
                (result["retained_omitting_one_seed"], result["retained_omitting_one_split"]),
                counts,
            )

    def test_refit_introduces_a_different_reversal(self):
        refit = sensitivity.digit_refit(self.records, self.refits)
        self.assertEqual(refit["mean_sign_changes"], {"normal": 4, "he": 3, "orthogonal": 3})
        after = refit["fixed_reversals_after"]
        self.assertEqual(set(after), {"digits/tanh/3/sgd"})
        result = after["digits/tanh/3/sgd"]
        self.assertEqual((result["wins"], result["losses"]), (21, 19))
        self.assertAlmostEqual(result["mean_gap"], 0.00872911)

    def test_pixel_and_progress_diagnostics(self):
        # The CLI check regenerates the whole report, including the six training batches.
        self.assertEqual(self.saved["test_exposure"]["digits"], {"total": 3600, "unique": 1601})
        self.assertEqual(self.saved["test_exposure"]["wine"], {"total": 360, "unique": 164})
        pixel = self.saved["digit_pixel"]
        self.assertEqual(set(pixel["original_z_by_seed"]), {"50000", "50006"})
        self.assertGreater(min(pixel["original_z_by_seed"].values()), pixel["other_max_abs_z"])
        flips = []
        for name, probe in pixel["after"].items():
            original = self.saved["reversals"][name]
            self.assertEqual(probe["wins"], original["wins"])
            if probe["mean_gap"] * original["mean_gap"] < 0:
                flips.append(name)
        self.assertEqual(flips, ["digits/relu/1/momentum"])
        self.assertEqual(
            self.saved["gradient_rank_correlations"]["he"],
            {"initial": 0.8, "gain": 0.8, "negative_quarter": -0.15},
        )

    def test_check_tolerates_only_small_replay_drift(self):
        replay = deepcopy(self.saved)
        result = replay["digit_pixel"]["after"]["digits/relu/1/sgd"]
        result["mean_gap"] += 1e-10
        sensitivity.verify(self.saved, replay)
        result["mean_gap"] += 1e-5
        with self.assertRaises(ValueError):
            sensitivity.verify(self.saved, replay)
        result["mean_gap"] -= 1e-5
        result["wins"] += 1
        with self.assertRaises(ValueError):
            sensitivity.verify(self.saved, replay)
