"""Plot 3: N₂ CCSD(T) accuracy vs. expected QPE runtime vs. bond length.

Run: .venv/bin/python plot_n2_cost_comparison.py --csv data/n2_plot3.csv
Writes n2_cost_comparison.png next to the CSV (or to --output-dir).

Two stacked panels on a shared bond-length x-axis:
  Top:    CCSD(T) error (mHa, log) with ε = 1.6 mHa chemical-accuracy line.
          Above the line = CCSD(T) has failed; QPE guarantees ε by construction.
  Bottom: Expected QPE wall time (s, log) = t_run / γ². The equilibrium
          single-run cost (γ²≈1 baseline) is shown as a dotted reference.

If a window exists where CCSD(T) has failed but QPE is still affordable
(< --afford-hours hours), it is shaded on both panels.
"""

from __future__ import annotations

import argparse
import csv
from itertools import groupby
from pathlib import Path

import numpy as np

CHEM_ACCURACY_MHA = 1.6
EQUILIBRIUM_ANGSTROM = 1.098
DEFAULT_AFFORD_HOURS = 10.0


def load_rows(csv_path: Path) -> list[dict]:
    def parse(v: str):
        if v in ("", "None"):
            return None
        if v in ("True", "False"):
            return v == "True"
        try:
            return float(v)
        except ValueError:
            return v

    with csv_path.open(newline="") as fh:
        return [{k: parse(val) for k, val in r.items()} for r in csv.DictReader(fh)]


def _xy(rows: list[dict], key: str, ok=None):
    x, y = [], []
    for r in rows:
        if ok is not None and not ok(r):
            continue
        v = r.get(key)
        if v is not None:
            x.append(r["bond_length_angstrom"])
            y.append(v)
    return np.asarray(x, dtype=float), np.asarray(y, dtype=float)


def plot(rows: list[dict], output_path: Path, afford_hours: float = DEFAULT_AFFORD_HOURS) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    afford_s = afford_hours * 3600

    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, figsize=(8, 7), sharex=True, layout="constrained",
        gridspec_kw={"height_ratios": [1, 1]},
    )

    # ------------------------------------------------------------------ top --
    x_e, y_e = _xy(rows, "ccsd_t_error_mHa",
                   ok=lambda r: r.get("ccsd_t_error_mHa") is not None)
    ax_top.plot(x_e, y_e, "o-", color="#2459a6", markersize=3,
                label="CCSD(T) error vs. FCI")
    ax_top.set_yscale("log")
    ax_top.axhline(CHEM_ACCURACY_MHA, color="firebrick", linestyle="--",
                   linewidth=1.2,
                   label=rf"Chemical accuracy ($\varepsilon$ = {CHEM_ACCURACY_MHA} mHa)")
    ax_top.text(
        0.99, CHEM_ACCURACY_MHA * 1.3, "CCSD(T) fails  ↑",
        transform=ax_top.get_yaxis_transform(), ha="right", va="bottom",
        fontsize=10, color="firebrick",
    )
    ax_top.text(
        0.99, CHEM_ACCURACY_MHA * 0.75, "↓  CCSD(T) reliable",
        transform=ax_top.get_yaxis_transform(), ha="right", va="top",
        fontsize=10, color="steelblue",
    )
    ax_top.set_ylabel("CCSD(T) error (mHa)", fontsize=13)
    ax_top.tick_params(labelsize=11)
    ax_top.grid(which="both", alpha=0.25)

    # Shade contiguous spans where CCSD(T) failed to converge
    failed_x = sorted(
        r["bond_length_angstrom"] for r in rows if r.get("status") == "ccsd_t_failed"
    )
    if failed_x:
        step = (rows[-1]["bond_length_angstrom"] - rows[0]["bond_length_angstrom"]) / (len(rows) - 1)
        spans, span_start = [], failed_x[0]
        for prev, cur in zip(failed_x, failed_x[1:]):
            if cur - prev > step * 1.5:
                spans.append((span_start, prev))
                span_start = cur
        spans.append((span_start, failed_x[-1]))
        label_added = False
        for lo, hi in spans:
            ax_top.axvspan(lo - step / 2, hi + step / 2, alpha=0.15, color="salmon",
                           zorder=0, label="_nolegend_" if label_added else "CCSD(T) failed to converge")
            label_added = True

    ax_top.legend(fontsize=10, loc="upper left")

    # --------------------------------------------------------------- bottom --
    x_q, y_q = _xy(rows, "seconds_expected",
                   ok=lambda r: r.get("seconds_expected") is not None)
    ax_bot.plot(x_q, y_q, "o-", color="#d62728", markersize=3,
                label=r"Expected QPE time ($= t_\mathrm{run}/\gamma^2$)")
    ax_bot.set_yscale("log")
    ax_bot.axhline(afford_s, color="darkgoldenrod", linestyle="--",
                   linewidth=1.2, label=f"QPE runtime cutoff ({afford_hours:g} h)")

    # Equilibrium single-run baseline (γ²≈1 ⟹ seconds_expected ≈ seconds_per_QPE)
    eq_candidates = [
        (abs(r["bond_length_angstrom"] - EQUILIBRIUM_ANGSTROM), r)
        for r in rows if r.get("seconds_per_QPE") is not None
    ]
    if eq_candidates:
        _, eq_row = min(eq_candidates, key=lambda t: t[0])
        baseline = eq_row["seconds_per_QPE"]
        ax_bot.axhline(baseline, color="gray", linestyle=":", linewidth=1.2,
                       label=f"Single-run QPE at γ²≈1 ({baseline:.0f} s)")

    ax_bot.set_ylabel("Expected QPE wall time (s)", fontsize=13)
    ax_bot.set_xlabel("N₂ bond length (Å)", fontsize=13)
    ax_bot.tick_params(labelsize=11)
    ax_bot.legend(fontsize=10, loc="upper left")
    ax_bot.grid(which="both", alpha=0.25)

    # -------------------------------------------------- shared decorations --
    for ax in (ax_top, ax_bot):
        ax.axvline(EQUILIBRIUM_ANGSTROM, color="gray", linestyle="--",
                   linewidth=0.8, alpha=0.6, label="_eq")

    # QPE advantage window: CCSD(T) has failed AND QPE still affordable
    bond_lo = rows[0]["bond_length_angstrom"]
    bond_hi = rows[-1]["bond_length_angstrom"]
    def qualifies(row):
        error = row.get("ccsd_t_error_mHa")
        seconds = row.get("seconds_expected")
        return (error is not None and error > CHEM_ACCURACY_MHA
                and seconds is not None and seconds < afford_s)

    windows = []
    for eligible, group in groupby(rows, key=qualifies):
        if eligible:
            points = [row["bond_length_angstrom"] for row in group]
            windows.append((points[0], points[-1]))
    if windows:
        for lo, hi in windows:
            for ax in (ax_top, ax_bot):
                ax.axvspan(lo, hi, alpha=0.12, color="gold", zorder=0)
        lo, hi = max(windows, key=lambda bounds: bounds[1] - bounds[0])
        from matplotlib.transforms import blended_transform_factory
        trans = blended_transform_factory(ax_bot.transData, ax_bot.transAxes)
        ax_bot.text(
            0.5 * (lo + hi),
            0.25,
            "QPE advantage\nwindow",
            transform=trans, ha="center", va="top", fontsize=10, color="goldenrod",
        )
    else:
        fig.text(
            0.99, 0.01,
            f"No QPE advantage window found (affordability ceiling: {afford_hours:.0f} h)",
            ha="right", va="bottom", fontsize=8, alpha=0.6,
        )

    ax_top.set_xlim(bond_lo, bond_hi)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    print(f"Saved {output_path}")
    if windows:
        for lo, hi in windows:
            print(f"QPE advantage window: {lo:.3f}–{hi:.3f} Å "
                  f"(CCSD(T) error > {CHEM_ACCURACY_MHA} mHa, QPE < {afford_hours:g} h)")
    else:
        print("No QPE advantage window found within the scan range.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--csv", type=Path, default=Path("data/n2_plot3.csv"))
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="Output directory (default: same as CSV)")
    parser.add_argument("--afford-hours", type=float, default=DEFAULT_AFFORD_HOURS,
                        help="Affordability ceiling for QPE (hours, default %(default)g)")
    args = parser.parse_args()
    rows = load_rows(args.csv)
    out_dir = args.output_dir or args.csv.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    plot(rows, out_dir / "n2_cost_comparison.png", afford_hours=args.afford_hours)


if __name__ == "__main__":
    main()
