"""Check local links, immutable figure inputs, and the documented research claims."""

import csv
import json
import re
import unittest
from pathlib import Path
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[1]


class ArtifactTests(unittest.TestCase):
    def test_internal_links(self):
        for source in [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]:
            for href in re.findall(r"\]\(([^)]+)\)", source.read_text()):
                target = (source.parent / href.partition("#")[0]).resolve()
                self.assertTrue(target.is_relative_to(ROOT) and target.exists(), (source, href))
        page = (ROOT / "docs/index.html").read_text()
        for link in re.findall(r'(?:src|href)="([^"]+)"', page):
            self.assertTrue((ROOT / "docs" / link).exists(), link)
        self.assertNotIn("/*FIGURE_DATA*/", page)
        self.assertNotIn("/*SWEEP_DATA*/", page)

    def test_readme_and_figure_match_results(self):
        summary = json.loads((ROOT / "results/summary.json").read_text())
        main = summary["replication/0.8/normal"]
        readme = (ROOT / "README.md").read_text()
        for value in main["mean_loss"]:
            self.assertIn(f"{value:.5f}", readme)
        self.assertIn(f"{main['wins']} of 300", readme)
        root = ElementTree.parse(ROOT / "figures/paired-loss.svg")
        text = " ".join(root.getroot().itertext())
        for rate in ("0.4", "0.8"):
            r = summary[f"replication/{rate}/normal"]
            self.assertIn(f"{r['wins']} wins for fixed scale", text)
            self.assertIn(f"{r['losses']} wins for Glorot", text)
            self.assertIn(f"Mean {r['mean_gap']:+.4f}", text)

    def test_digit_reversals_change_under_rescaling(self):
        with (ROOT / "results/digit_probes.csv").open() as f:
            rows = [
                r
                for r in csv.DictReader(f)
                if r["initializer"] == "normal" and r["reversal"] == "True"
            ]

        def conditions(mode):
            return {
                (r["activation"], r["depth"], r["optimizer"]) for r in rows if r["input"] == mode
            }

        self.assertEqual(len(conditions("test_loss")), 3)
        self.assertEqual(conditions("constant_mask_loss"), conditions("test_loss"))
        self.assertEqual(conditions("capped_loss"), {("tanh", "3", "momentum")})
        self.assertEqual(conditions("refit_loss"), {("tanh", "3", "sgd")})
        self.assertFalse(conditions("test_loss") & conditions("refit_loss"))
