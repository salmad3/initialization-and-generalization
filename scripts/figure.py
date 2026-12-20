"""Generate the README loss plot from the two replication conditions."""

import argparse
import csv
import math
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "figures/paired-loss.svg"
RATES = (0.8, 0.4)

STYLE = """
text { font: 16px -apple-system, BlinkMacSystemFont, 'Segoe UI', 'Helvetica Neue', Arial, sans-serif;
       font-variant-numeric: tabular-nums; fill: #54606a }
.title, .rate, .estimate { fill: #1a2024; font-weight: 600; letter-spacing: -.3px }
.title { font-size: 21px }
.rate { font-size: 19px }
.estimate { font-size: 17px }
.tick { font-size: 14px }
.count { fill: currentColor; font-weight: 500 }
.grid { stroke: #d5dbe0 }
.zero { stroke: #88939e }
.fixed { color: #056993 }
.glorot { color: #af440e }
.bars { fill: currentColor; opacity: .79 }
.span { stroke: currentColor; stroke-width: 1.5 }
.mean { stroke: #1a2024; stroke-width: 1.3; stroke-dasharray: 4 5 }
.mark { fill: #1a2024 }
@media (prefers-color-scheme: dark) {
  text { fill: #afb8c1 }
  .title, .rate, .estimate, .mark { fill: #f1f1ec }
  .grid { stroke: #333d49 }
  .zero { stroke: #758190 }
  .fixed { color: #7dcbf4 }
  .glorot { color: #ff9e67 }
  .mean { stroke: #f1f1ec }
}
@media (prefers-reduced-motion: no-preference) {
  .trace { animation: trace 1.4s cubic-bezier(.18,.6,.25,1) both }
  .later { animation-delay: .18s }
  @keyframes trace { from { stroke-dashoffset: 36 } to { stroke-dashoffset: 0 } }
}
"""


def load_gaps(path: Path) -> dict[float, list[float]]:
    """Pair first, then rank. Never match the two marginal distributions by rank."""
    losses = {}
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["grid"] != "replication":
                continue
            key = (float(row["rate"]), int(row["dataset_seed"]), int(row["training_seed"]))
            pair = losses.setdefault(key, {})
            value = float(row["test_loss"])
            if row["initializer"] in pair or not math.isfinite(value) or value < 0:
                raise ValueError(f"Duplicate or invalid measurement for {key}")
            pair[row["initializer"]] = value

    expected = {(r, d, s) for r in RATES for d in range(30000, 30030) for s in range(30, 40)}
    if losses.keys() != expected or any(p.keys() != {"normal", "glorot"} for p in losses.values()):
        raise ValueError("Missing or extra measurements in the 30 × 10 replication grid")

    gaps = {rate: [] for rate in RATES}
    for (rate, _, _), pair in losses.items():
        delta = pair["normal"] - pair["glorot"]
        if not -0.07 <= delta <= 0.20 or delta == 0:
            raise ValueError("Update the fixed chart limits or add an explicit tie region")
        gaps[rate].append(delta)
    return {rate: sorted(values) for rate, values in gaps.items()}


def panel(rate: float, gaps: list[float], top: int) -> str:
    # Two horizontal units per observation and 600 vertical units per nat, at both rates.
    def y(value: float) -> str:
        return f"{145 - 600 * value:.2f}"

    avg = fmean(gaps)
    pivot = sum(x < 0 for x in gaps)
    lines = [
        f'<g transform="translate(0 {top})">',
        f'<text class="rate" x="62">Learning rate {rate}</text>',
        '<path class="mean" d="M487 -6h43"/><circle class="mark" cx="487" cy="-6" r="3"/>',
        f'<text class="estimate" x="662" text-anchor="end">Mean {avg:+.4f}</text>',
    ]
    for tick in (0.2, 0.1, 0, -0.05):
        label = f"{tick:+.2f}".replace("-", "−") if tick else "0"
        kind = "grid" if tick else "zero"
        lines.append(
            f'<text class="tick" x="51" y="{y(tick)}" dy="5" text-anchor="end">'
            f'{label}</text><path class="{kind}" d="M62 {y(tick)}h600"/>'
        )
    for start, end, name, css in (
        (0, pivot, "fixed scale", "fixed"),
        (pivot, 300, "Glorot", "glorot"),
    ):
        # A single stepped path keeps adjacent bars seamless at phone widths.
        steps = "".join(f"V{y(value)}h2" for value in gaps[start:end])
        bars = f"M{62 + 2 * start} 145{steps}V145Z"
        count = end - start
        lines.extend(
            [
                f'<g class="{css}">',
                f'<path class="bars" d="{bars}"/>',
                f'<path class="span" d="M{64 + 2 * start} 192h{2 * count - 4}"/>',
                (
                    f'<text class="count" x="{62 + start + end}" y="216" text-anchor="middle">'
                    f"{count} wins for {name}</text></g>"
                ),
            ]
        )
    delay = " later" if rate == RATES[1] else ""
    lines.append(
        f'<path class="mean trace{delay}" d="M62 {y(avg)}h600"/>'
        f'<circle class="mark" cx="62" cy="{y(avg)}" r="3"/></g>'
    )
    return "\n".join(lines)


def build() -> str:
    data = load_gaps(ROOT / "results/replication.csv")
    desc = " ".join(
        f"At rate {r}, fixed scale has lower loss in {sum(v < 0 for v in gaps)} of 300 pairs. "
        f"The mean difference is {fmean(gaps):+.4f} nats."
        for r, gaps in data.items()
    )
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="666" height="610"
    viewBox="0 0 666 610" role="img" aria-labelledby="title desc">
<title id="title">Two moons. Test log loss for fixed standard deviation 0.01 minus Glorot</title>
<desc id="desc">Pairs are ranked separately at each learning rate. {desc}</desc>
<style>{STYLE}</style>
<text class="title" x="4" y="23">Paired test log loss differences</text>
<text x="662" y="23" text-anchor="end">Fixed scale − Glorot, in nats</text>
<path class="grid" d="M4 38H662"/>
{panel(0.8, data[0.8], 75)}
{panel(0.4, data[0.4], 338)}
<text x="4" y="598">Each panel ranks 300 pairs. Width shows wins and height shows the margin.</text>
</svg>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Fail if the saved plot is stale")
    args = parser.parse_args()
    svg = build().encode("utf-8")
    if args.check:
        if not OUTPUT.is_file() or OUTPUT.read_bytes() != svg:
            raise SystemExit("Regenerate figures/paired-loss.svg with python scripts/figure.py")
    else:
        OUTPUT.parent.mkdir(exist_ok=True)
        OUTPUT.write_bytes(svg)


if __name__ == "__main__":
    main()
