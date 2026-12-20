"""Check local links, immutable figure inputs, and the documented research claims."""

import csv
import json
import re
import unittest
from html.parser import HTMLParser
from pathlib import Path
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[1]


class ReadmeImages(HTMLParser):
    def __init__(self):
        super().__init__()
        self.images = []

    def handle_starttag(self, tag, attrs):
        if tag in ("source", "img"):
            self.images.append(dict(attrs))


class ArtifactTests(unittest.TestCase):
    def test_internal_links(self):
        for source in [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]:
            for href in re.findall(r"\]\(([^)]+)\)", source.read_text(encoding="utf-8")):
                path, _, anchor = href.partition("#")
                target = (source.parent / path).resolve() if path else source
                self.assertTrue(target.is_relative_to(ROOT) and target.is_file(), (source, href))
                if anchor and target.suffix == ".md":
                    headings = re.findall(
                        r"^#+ (.+)$", target.read_text(encoding="utf-8"), re.MULTILINE
                    )
                    slugs = [
                        re.sub(r"[^\w -]", "", title.lower()).replace(" ", "-")
                        for title in headings
                    ]
                    self.assertIn(anchor, slugs, (source, href))
        page = (ROOT / "docs/index.html").read_text(encoding="utf-8")
        for link in re.findall(r'(?:src|href)="([^"]+)"', page):
            self.assertTrue((ROOT / "docs" / link).exists(), link)
        self.assertNotIn("/*FIGURE_DATA*/", page)
        self.assertNotIn("/*SWEEP_DATA*/", page)

    def test_readme_matches_results(self):
        summary = json.loads((ROOT / "results/summary.json").read_text(encoding="utf-8"))
        main = summary["replication/0.8/normal"]
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        for value in main["mean_loss"]:
            self.assertIn(f"{value:.5f}", readme)
        self.assertIn(f"{main['wins']} of 300", readme)
        for field in ("win_margin", "loss_margin"):
            self.assertIn(f"{main[field]:.5f}", readme)
        for value in [main["mean_gap"], *main["dataset_interval"]]:
            self.assertIn(f"{value:+.5f}".replace("-", "−"), readme)
        report = json.loads((ROOT / "results/sensitivity.json").read_text(encoding="utf-8"))
        group = report["replication"]["0.8"]["final_training_loss_above_0.20"]
        self.assertTrue(group["exact_largest_gaps"])
        self.assertIn(f"{group['fixed']} largest wins", readme)
        self.assertIn(f"Inspect rank {group['other_pairs'] + 1}", readme)
        self.assertIn("[Explore locally](#explore-locally)", readme)

    def test_responsive_picture(self):
        parser = ReadmeImages()
        parser.feed((ROOT / "README.md").read_text(encoding="utf-8"))
        phone, fallback = parser.images
        self.assertEqual(phone["media"], "(max-width: 560px)")
        self.assertEqual(phone["srcset"], "figures/paired-loss-mobile.svg")
        self.assertEqual(fallback["src"], "figures/paired-loss.svg")
        self.assertTrue(fallback["alt"].strip())

    def test_ranked_losses_and_means_in_both_layouts(self):
        summary = json.loads((ROOT / "results/summary.json").read_text(encoding="utf-8"))
        for filename in ("paired-loss.svg", "paired-loss-mobile.svg"):
            root = ElementTree.parse(ROOT / "figures" / filename).getroot()
            panels = root.findall("{*}g")
            self.assertEqual(len(panels), 2)
            for rate, panel in zip(("0.8", "0.4"), panels, strict=True):
                with self.subTest(filename=filename, rate=rate):
                    row = summary[f"replication/{rate}/normal"]
                    n, m = row["wins"], row["losses"]
                    texts = ["".join(t.itertext()) for t in panel.findall("{*}text")]
                    self.assertIn(f"Learning rate {rate}", texts)
                    self.assertIn(f"Mean {row['mean_gap']:+.4f}", texts)
                    if "mobile" in filename:
                        self.assertIn(f"Fixed scale {n}", texts)
                        self.assertIn(f"Glorot {m}", texts)
                    else:
                        self.assertIn(f"{n} wins for fixed scale", texts)
                        self.assertIn(f"{m} wins for Glorot", texts)
                    paths = panel.findall(".//{*}path[@class='bars']")
                    self.assertEqual([p.get("d").count("h2") for p in paths], [n, m])

                    # Check the actual mean line against the scale drawn in this panel.
                    ticks = {
                        t.text: float(t.get("y")) for t in panel.findall("{*}text[@class='tick']")
                    }
                    scale = (ticks["0"] - ticks["+0.20"]) / 0.20
                    expected = ticks["0"] - row["mean_gap"] * scale
                    line = panel.find("{*}path[@mask='url(#average)']")
                    self.assertEqual(line.get("d"), f"M0 {expected:.2f}h600")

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
