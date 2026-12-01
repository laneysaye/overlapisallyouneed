"""Plot HF–FCI overlap versus atom count for open, evenly spaced linear H chains.

Run: .venv/bin/python plot_hydrogen_chain_overlap.py
Defaults: H2, H4, ..., H12; STO-3G; neighbor spacings 0.74 and 1.5 Angstrom.
Writes hydrogen_chain_overlap.csv, one combined PNG (linear + log panels),
and hydrogen_chain_fit.csv.
Use --max-atoms 14 to extend the scan; FCI cost grows rapidly with atom count.
"""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.stats import linregress

from compute_molecule import _estimate_fci_memory, prepare_hartree_fock
from plot_n2_overlap import calculate_overlap


def scan_chains(atom_counts, spacings, csv_path, memory_limit_gb=4.0):
    """Calculate each chain independently; different sizes have different AO bases.

    Memory is an estimate with a 20-vector safety multiplier, not a hard cap.
    Failed or skipped points are recorded explicitly and left as gaps in plots.
    """
    fields = ["n_atoms", "spacing_angstrom", "gamma_sq", "rhf_energy_hartree",
              "fci_energy_hartree", "fci_s2", "rhf_initially_stable", "rhf_stable",
              "fci_det_count", "fci_mem_estimate_gb", "status"]
    rows = []
    with Path(csv_path).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for spacing in spacings:
            for n in atom_counts:
                determinants, memory = _estimate_fci_memory(n, n // 2, n // 2)
                row = dict.fromkeys(fields)
                row.update(n_atoms=n, spacing_angstrom=spacing,
                           fci_det_count=determinants, fci_mem_estimate_gb=memory)
                print(f"H{n}, spacing={spacing:g} Å: {determinants:,} determinants, "
                      f"estimated {memory:.3f} GB", flush=True)
                if memory > memory_limit_gb:
                    row["status"] = "skipped_memory"
                else:
                    # No density seeding across different atom counts: dimensions differ.
                    hf = prepare_hartree_fock(
                        [("H", (0, 0, i * spacing)) for i in range(n)],
                        basis="sto-3g", spin=0,
                    )
                    row.update(rhf_energy_hartree=hf.rhf_energy,
                               rhf_initially_stable=hf.rhf_initially_stable,
                               rhf_stable=hf.rhf_stable)
                    try:
                        energy, overlap, s2 = calculate_overlap(hf)
                    except RuntimeError as exc:
                        row["status"] = str(exc)
                    else:
                        row.update(fci_energy_hartree=energy, gamma_sq=overlap,
                                   fci_s2=s2, status="ok")
                writer.writerow(row)
                handle.flush()
                rows.append(row)
                print(f"  {row['status']}; gamma²={row['gamma_sq']}; "
                      f"<S²>={row['fci_s2']}", flush=True)
    return rows


def fit_decay(rows, min_atoms=6):
    """OLS fit ln(gamma²)=intercept+slope*n; omit H2/H4 by default.

    Slope standard errors describe finite-size fit residuals, not uncertainty
    in the deterministic FCI calculation or proof of asymptotic scaling.
    """
    fits = []
    for spacing in sorted({r["spacing_angstrom"] for r in rows}):
        valid = [r for r in rows if r["spacing_angstrom"] == spacing
                 and r["status"] == "ok" and r["n_atoms"] >= min_atoms
                 and r["gamma_sq"] > 0 and np.isfinite(r["gamma_sq"])]
        if len(valid) < 3:
            print(f"Spacing {spacing:g} Å: need 3 valid points for slope uncertainty")
            continue
        fit = linregress([r["n_atoms"] for r in valid],
                         np.log([r["gamma_sq"] for r in valid]))
        fits.append(dict(spacing_angstrom=spacing, slope=fit.slope,
                         slope_stderr=fit.stderr, intercept=fit.intercept,
                         r_squared=fit.rvalue ** 2, n_points=len(valid),
                         min_atoms=min(r["n_atoms"] for r in valid),
                         max_atoms=max(r["n_atoms"] for r in valid)))
        print(f"Spacing {spacing:g} Å: ln(gamma²) slope={fit.slope:.6g} "
              f"± {fit.stderr:.3g} (1 SE), R²={fit.rvalue ** 2:.4f}")
    return fits


def plot_chains(rows, fits, output_dir):
    """One combined figure: linear (left) and logarithmic (right) overlap axes."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    from plot_style import apply_report_style
    apply_report_style()

    fig, (ax_lin, ax_log) = plt.subplots(1, 2, figsize=(10, 4),
                                         layout="constrained")
    # Distinct color + marker per spacing so series survive grayscale printing.
    series_styles = [("o", "#1f77b4"), ("s", "#d62728"), ("^", "#2ca02c"),
                     ("D", "#9467bd")]
    for index, spacing in enumerate(sorted({r["spacing_angstrom"] for r in rows})):
        marker, color = series_styles[index % len(series_styles)]
        points = [r for r in rows if r["spacing_angstrom"] == spacing]
        x = [r["n_atoms"] for r in points]
        y = [r["gamma_sq"] if r["status"] == "ok" and r["gamma_sq"] > 0
             else np.nan for r in points]
        label = f"Spacing {spacing:g} Å"
        for ax, log_scale in [(ax_lin, False), (ax_log, True)]:
            line, = ax.plot(x, y, marker=marker, linestyle="-", color=color,
                            label=label)
            # Fit only on the log plot, within the observed fitting interval.
            if log_scale:
                for fit in fits:
                    if fit["spacing_angstrom"] == spacing:
                        xx = np.linspace(fit["min_atoms"], fit["max_atoms"], 100)
                        ax.plot(xx, np.exp(fit["intercept"] + fit["slope"] * xx),
                                "--", color=color, alpha=0.8,
                                label="Exponential fit")
    ax_lin.set_ylim(0, 1.02)
    ax_lin.set(xlabel="Number of hydrogen atoms, n",
               ylabel=r"$\gamma^2 = |\langle \mathrm{RHF}|\mathrm{FCI}\rangle|^2$")
    ax_log.set_yscale("log")
    ax_log.set(xlabel="Number of hydrogen atoms, n")
    for ax in (ax_lin, ax_log):
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(which="major", alpha=0.25)
        ax.legend(loc="best")
    fig.savefig(output_dir / "hydrogen_chain_overlap.png")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-atoms", type=int, default=12)
    parser.add_argument("--spacings", type=float, nargs="+", default=[0.74, 1.5])
    parser.add_argument("--memory-limit-gb", type=float, default=4.0)
    parser.add_argument("--fit-min-atoms", type=int, default=6)
    parser.add_argument("--output-dir", type=Path, default=Path("."))
    args = parser.parse_args()
    if args.max_atoms < 2 or args.max_atoms % 2:
        parser.error("--max-atoms must be an even integer >= 2")
    if any(not np.isfinite(s) or s <= 0 for s in args.spacings):
        parser.error("Spacings must be positive and finite")
    if not np.isfinite(args.memory_limit_gb) or args.memory_limit_gb <= 0:
        parser.error("Memory limit must be positive and finite")
    if args.fit_min_atoms < 2:
        parser.error("--fit-min-atoms must be >= 2")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = scan_chains(range(2, args.max_atoms + 1, 2), sorted(set(args.spacings)),
                       args.output_dir / "hydrogen_chain_overlap.csv", args.memory_limit_gb)
    if not any(r["status"] == "ok" and r["gamma_sq"] > 0 for r in rows):
        raise RuntimeError("No positive valid overlaps; see CSV for skipped/failed points")
    fits = fit_decay(rows, args.fit_min_atoms)
    with (args.output_dir / "hydrogen_chain_fit.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["spacing_angstrom", "slope",
            "slope_stderr", "intercept", "r_squared", "n_points", "min_atoms", "max_atoms"])
        writer.writeheader()
        writer.writerows(fits)
    plot_chains(rows, fits, args.output_dir)
    print(f"Saved hydrogen chain plots, data, and fits in {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
