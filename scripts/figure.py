"""Generate the README loss plot from the two replication conditions."""

import argparse
import csv
import math
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "figures"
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
  .sweep {
    stroke-dasharray: var(--reach, 600);
    animation: reveal 1.08s cubic-bezier(.32,.1,.25,1) .12s both;
  }
  .average { animation: reveal .8s cubic-bezier(.2,.55,.32,1) .96s both }
  @keyframes reveal { from { stroke-dashoffset: var(--reach, 600) } to { stroke-dashoffset: 0 } }
}
"""

PHONE_STYLE = """
text { font-size: 30px }
.title { font-size: 36px }
.rate { font-size: 32px }
.estimate { font-size: 30px }
.tick { font-size: 28px }
.count { font-size: 30px; letter-spacing: -.5px }
.count tspan { font-weight: 650 }
.grid, .zero { stroke-width: 1.6 }
.span { stroke-width: 3 }
.mean { stroke-width: 2.2; stroke-dasharray: 6 6 }
"""


@dataclass(frozen=True)
class Layout:
    filename: str
    width: int
    height: int
    left: int
    tops: tuple[int, int]
    baseline: int
    scale: int
    span: int
    counts: int
    mobile: bool = False


# Both figures use two horizontal units per pair. The phone has more space for
# tick labels and a taller plot so the mean at 0.8 stays distinct from zero.
DESKTOP = Layout(
    "paired-loss.svg",
    width=666,
    height=566,
    left=62,
    tops=(75, 338),
    baseline=145,
    scale=600,
    span=192,
    counts=216,
)
PHONE = Layout(
    "paired-loss-mobile.svg",
    width=708,
    height=832,
    left=100,
    tops=(154, 522),
    baseline=190,
    scale=750,
    span=255,
    counts=295,
    mobile=True,
)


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


def reveal(name: str, start: int | None = None) -> str:
    """Change contrast only. The faint layer keeps every rank visible from frame one."""
    if start is None:
        d, attrs = "M0 140H600", 'class="sweep average"'
    else:
        # Reset the dash at the split so both directions advance at the same speed.
        d = f"M{start} 140H0 M{start} 140H600"
        attrs = f'class="sweep" style="--reach: {max(start, 600 - start)}"'
    return f"""<mask id="{name}" maskUnits="userSpaceOnUse" x="-4" y="0" width="608" height="280">
<rect x="-4" width="608" height="280" fill="white" opacity=".36"/>
<path {attrs} d="{d}" stroke="white" stroke-width="280" fill="none"/>
</mask>"""


def panel(layout: Layout, index: int, gaps: list[float]) -> str:
    def y(value: float) -> str:
        return f"{layout.baseline - layout.scale * value:.2f}"

    avg = fmean(gaps)
    pivot = sum(x < 0 for x in gaps)
    phone = layout.mobile
    key_x, key_y, radius = (332, -10, 5) if phone else (425, -6, 3)
    mask = f"wins-{index}"
    lines = [
        f'<g transform="translate({layout.left} {layout.tops[index]})">',
        f'<text class="rate">Learning rate {RATES[index]}</text>',
        f'<path class="mean" d="M{key_x} {key_y}h43"/>',
        f'<circle class="mark" cx="{key_x}" cy="{key_y}" r="{radius}"/>',
        f'<text class="estimate" x="600" text-anchor="end">Mean {avg:+.4f}</text>',
    ]
    for tick in (0.2, 0.1, 0, -0.05):
        label = f"{tick:+.2f}".replace("-", "−") if tick else "0"
        kind = "grid" if tick else "zero"
        lines.append(
            f'<text class="tick" x="{-14 if phone else -11}" y="{y(tick)}" '
            f'dy=".34em" text-anchor="end">{label}</text>'
            f'<path class="{kind}" d="M0 {y(tick)}h600"/>'
        )

    lines.extend([reveal(mask, 2 * pivot), f'<g mask="url(#{mask})">'])
    labels = []
    for start, end, name, css in (
        (0, pivot, "Fixed scale" if phone else "fixed scale", "fixed"),
        (pivot, len(gaps), "Glorot", "glorot"),
    ):
        # A single stepped path keeps adjacent bars seamless at phone widths.
        steps = "".join(f"V{y(value)}h2" for value in gaps[start:end])
        bars = f"M{2 * start} {layout.baseline}{steps}V{layout.baseline}Z"
        count = end - start
        lines.append(
            f'<g class="{css}"><path class="bars" d="{bars}"/>'
            f'<path class="span" d="M{2 * start + 2} {layout.span}h{2 * count - 4}"/></g>'
        )
        label = f'{name} <tspan dx="3">{count}</tspan>' if phone else f"{count} wins for {name}"
        labels.append(
            f'<text class="count {css}" x="{start + end}" y="{layout.counts}" '
            f'text-anchor="middle">{label}</text>'
        )
    lines.extend(["</g>", *labels])
    lines.append(
        f'<path class="mean" mask="url(#average)" d="M0 {y(avg)}h600"/>'
        f'<circle class="mark" cx="0" cy="{y(avg)}" r="{radius}"/></g>'
    )
    return "\n".join(lines)


def build(layout: Layout, data: dict[float, list[float]]) -> str:
    desc = " ".join(
        f"At rate {r}, fixed scale has lower loss in {sum(v < 0 for v in gaps)} of 300 pairs. "
        f"The mean difference is {fmean(gaps):+.4f} nats."
        for r, gaps in data.items()
    )
    if layout.mobile:
        heading = """<text class="title" x="6" y="35">Paired test log loss differences</text>
<text x="6" y="80">Fixed scale − Glorot, in nats</text>
<path class="grid" d="M6 102H700"/>"""
    else:
        heading = """<text class="title" x="4" y="23">Paired test log loss differences</text>
<text x="662" y="23" text-anchor="end">Fixed scale − Glorot, in nats</text>
<path class="grid" d="M4 38H662"/>"""
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="{layout.width}" height="{layout.height}"
    viewBox="0 0 {layout.width} {layout.height}" role="img" aria-labelledby="title desc">
<title id="title">Two moons. Test log loss for fixed standard deviation 0.01 minus Glorot</title>
<desc id="desc">Pairs are ranked separately at each learning rate. {desc}</desc>
<style>{STYLE}{PHONE_STYLE if layout.mobile else ""}</style>
{heading}
{reveal("average")}
{panel(layout, 0, data[RATES[0]])}
{panel(layout, 1, data[RATES[1]])}
</svg>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Fail if a saved plot is stale")
    args = parser.parse_args()
    data = load_gaps(ROOT / "results/replication.csv")
    for layout in (DESKTOP, PHONE):
        path = FIGURES / layout.filename
        svg = build(layout, data).encode("utf-8")
        if args.check:
            if not path.is_file() or path.read_bytes() != svg:
                raise SystemExit(
                    f"Regenerate {path.relative_to(ROOT)} with python scripts/figure.py"
                )
        else:
            FIGURES.mkdir(exist_ok=True)
            path.write_bytes(svg)


if __name__ == "__main__":
    main()
