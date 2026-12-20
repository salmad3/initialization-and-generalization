"""Check the post hoc findings against paired measurements and the replay report."""

import json
import unittest
from copy import deepcopy
from itertools import product
from pathlib import Path

import numpy as np

from initlab import analyze, delay, network, sensitivity, sweep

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

    def test_pixel_diagnostics(self):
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

    def test_gradient_rank_correlations(self):
        cells = list(
            product(sweep.TASKS, network.ACTIVATIONS, map(str, sweep.DEPTHS), network.RATES)
        )
        diagnostics = sensitivity.gradients(self.records, cells)
        for name, expected in {
            "normal": (-0.05, 0.20, 0.275, 0.30),
            "glorot": (0.70, 0.70, 0.70, 0.10),
            "he": (0.80, 0.80, 0.675, -0.15),
            "orthogonal": (0.70, 0.70, 0.70, 0.175),
        }.items():
            metrics = ("initial", "gain", "relative_gain", "negative_quarter")
            np.testing.assert_allclose([diagnostics[name][m] for m in metrics], expected)

    def test_delay_margins_losses_and_paired_gradients(self):
        tasks = sensitivity.delay_summary(ROOT, self.records)
        self.assertEqual(analyze.round_floats(tasks), self.saved["delay"])
        ratios = []
        for task, baseline, median, active, norms in (
            ("moons", 0.69315, 0.69315, 2, (0.000136, 0.013597, 0.087655)),
            ("digits", 0.69312, 0.69319, 12, (0.000277, 0.027965, 0.187492)),
            ("wine", 0.67240, 0.00265, 9, (0.000255, 0.025435, 0.155282)),
        ):
            row = tasks[task]
            self.assertEqual(row["sweep_matches_within_5e-13"], 80)
            self.assertAlmostEqual(row["constant_loss"], baseline, places=5)
            self.assertAlmostEqual(row["fixed_4x"]["median_loss"], median, places=5)
            self.assertEqual(row["fixed_4x"]["active_without_progress"], active)
            for margin in ("0.01", "0.05", "0.10"):
                early = 5 if task == "wine" and margin == "0.01" else 0
                final = 30 if task == "wine" else 0
                self.assertEqual(row["fixed_progress_by_margin"][margin], [0, 0, 0, early, final])
            for name, expected in zip(delay.METHODS, norms, strict=True):
                self.assertAlmostEqual(row["median_initial_gradient"][name], expected, places=6)
            ratios.extend(row["paired_gradient_ratio_range"])
        self.assertEqual((round(min(ratios), 1), round(max(ratios), 1)), (98.1, 101.1))
        wine = tasks["wine"]["fixed_4x"]
        self.assertEqual(wine["progress_by_seed"], {"50": 7, "51": 0, "52": 7, "53": 8, "54": 8})
        self.assertEqual([round(x, 5) for x in wine["progress_loss_range"]], [0.00093, 0.25772])
        self.assertEqual([round(x, 5) for x in wine["no_progress_loss_range"]], [0.66970, 0.67366])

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
