"""Plot FCI wall-clock time vs. projected QPE runtime for linear H chains.

Run: .venv/bin/python plot_hydrogen_chain_qpe_cost.py --output-dir data/
Defaults: H2, H4, ..., H12; STO-3G; neighbor spacing 0.74 Angstrom.
Writes hydrogen_chain_qpe_cost.csv and hydrogen_chain_qpe_cost.png.

For each chain, compute_molecule() runs RHF -> FCI -> CCSD(T) (FCI timed as the
median of --fci-repeats kernel calls on this machine), and qpe_cost() estimates
the fault-tolerant QPE runtime from the same orbitals and gamma^2.

The two times are not measured the same way: FCI is measured on this laptop,
while QPE is a projected surface-code runtime (1 us code cycle, 1e-3 physical
error rate). Chains whose FCI exceeds --memory-limit-gb still get a QPE
estimate (single run only; the gamma^2-adjusted value needs FCI).

Requires openfermion + jax/jaxlib (Python >= 3.10 on macOS), like QPE_cost.py.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from compute_molecule import compute_molecule
from QPE_cost import qpe_cost

FIELDS = [
    "n_atoms", "spacing_angstrom", "n_orb", "fci_skipped", "fci_seconds",
    "gamma2", "fci_spin_ok", "lam", "toffoli_per_QPE", "logical_qubits",
    "physical_qubits", "seconds_per_QPE", "seconds_expected",
    "expected_toffolis", "e_rhf", "e_fci", "e_ccsd_t", "rhf_stable", "status",
]


def h_chain(n: int, spacing: float) -> list[tuple[str, tuple[float, float, float]]]:
    return [("H", (0.0, 0.0, i * spacing)) for i in range(n)]


def scan_chains(atom_counts, spacing, csv_path, memory_limit_gb=4.0, fci_repeats=3):
    """Run compute_molecule + qpe_cost for each chain, writing rows as they finish."""
    rows = []
    with Path(csv_path).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        for n in atom_counts:
            print(f"H{n}, spacing={spacing:g} Å ...", flush=True)
            # No dm0 seeding: different chain lengths have different AO bases.
            res = compute_molecule(
                h_chain(n, spacing), basis="sto-3g", label=f"H{n}",
                fci_mem_limit_gb=memory_limit_gb, fci_repeats=fci_repeats,
            )
            row = dict.fromkeys(FIELDS)
            row.update(n_atoms=n, spacing_angstrom=spacing, n_orb=res.n_orb,
                       fci_skipped=res.fci_skipped, rhf_stable=res.rhf_stable)
            row.update(fci_seconds=res.fci_time_median, gamma2=res.gamma_sq,
                       fci_spin_ok=res.fci_spin_ok, e_rhf=res.rhf_energy,
                       e_fci=res.fci_energy, e_ccsd_t=res.ccsd_t_energy)
            if not res.rhf_converged:
                row["status"] = "rhf_not_converged"
            else:
                try:
                    row.update(qpe_cost(res))
                except ValueError as exc:
                    row["status"] = "qpe_cost_failed"
                    print(f"  QPE costing failed: {exc}", flush=True)
                else:
                    if res.fci_skipped:
                        row["status"] = "fci_skipped_memory"
                    elif not res.fci_spin_ok:
                        row["status"] = "fci_wrong_spin"
                    else:
                        row["status"] = "ok"
            writer.writerow(row)
            handle.flush()
            rows.append(row)
            print(f"  {row['status']}; FCI {row['fci_seconds']} s; "
                  f"QPE {row['seconds_per_QPE']} s/run; gamma²={row['gamma2']}",
                  flush=True)
    return rows


def plot_costs(rows, spacing, output_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    def series(key):
        return [r[key] if r.get(key) is not None else np.nan for r in rows]

    x = [r["n_atoms"] for r in rows]
    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    ax.plot(x, series("fci_seconds"), "o-", markersize=3, label="FCI (measured, this machine)")
    ax.plot(x, series("seconds_per_QPE"), "s-", markersize=3,
            label="QPE, single run (projected)")
    ax.plot(x, series("seconds_expected"), "s--", markersize=3, alpha=0.8,
            label=r"QPE, expected $= t_\mathrm{run}/\gamma^2$ (projected)")
    ax.set_yscale("log")
    ax.set(xlabel="Number of hydrogen atoms, n",
           ylabel="Wall-clock time (s)",
           title=f"Linear hydrogen chains (STO-3G, spacing {spacing:g} Å): "
                 "FCI vs. QPE runtime")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(which="both", alpha=0.25)
    ax.xaxis.label.set_size(13)
    ax.yaxis.label.set_size(13)
    ax.title.set_size(13)
    ax.tick_params(labelsize=11)
    ax.legend(fontsize=10)
    ax.text(0.99, 0.02,
            "QPE: double-factorized qubitization, ΔE = 1.6 mHa,\n"
            "surface code (1 µs cycle, p = 1e-3)",
            transform=ax.transAxes, fontsize=7, alpha=0.7, ha="right", va="bottom")
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def load_rows(csv_path):
    """Read a CSV written by scan_chains back into typed rows."""
    def parse(value):
        if value in ("", "None"):
            return None
        if value in ("True", "False"):
            return value == "True"
        try:
            return float(value)
        except ValueError:
            return value

    with Path(csv_path).open(newline="") as handle:
        rows = [{k: parse(v) for k, v in r.items()} for r in csv.DictReader(handle)]
    for r in rows:
        r["n_atoms"] = int(r["n_atoms"])
    return rows


def _crossover(log_fci, log_qpe):
    """Last n in [1, 500] where log_fci(n) - log_qpe(n) goes from - to +.

    The difference is convex in n (exponential/linear-in-log minus k*log n), so
    it changes sign at most twice; the last upward crossing is where FCI
    overtakes QPE for good. Returns (n, None) when the curves do not cross.
    """
    grid = np.linspace(1.0, 500.0, 50_000)
    diff = log_fci(grid) - log_qpe(grid)
    up = np.nonzero(np.diff(np.sign(diff)) > 0)[0]
    if not up.size:
        return None
    i = up[-1]
    return float(np.interp(0.0, diff[i:i + 2], grid[i:i + 2]))


def fit_scaling(rows):
    """Fit the scaling of each cost with chain length n.

    - FCI time:          A * exp(b n)
    - QPE single run:    c * n**k
    - overlap gamma^2:   g0 * exp(-alpha n)   (orthogonality catastrophe)
    - QPE expected:      c * n**k / gamma^2(n)  (product of the two fits above)

    All fits are least squares on log(value), so every chain counts equally.
    gamma^2 is fitted only on chains where FCI ran and found the right spin.
    """
    def points(key, ok=lambda r: True):
        pts = [(r["n_atoms"], r[key]) for r in rows
               if r.get(key) is not None and r[key] > 0 and ok(r)]
        n, v = map(np.asarray, zip(*pts))
        return n.astype(float), v.astype(float)

    n_f, t_f = points("fci_seconds")
    b, ln_a = np.polyfit(n_f, np.log(t_f), 1)
    n_q, t_q = points("seconds_per_QPE")
    k, ln_c = np.polyfit(np.log(n_q), np.log(t_q), 1)
    n_g, g = points("gamma2", ok=lambda r: r.get("fci_spin_ok") is True)
    neg_alpha, ln_g0 = np.polyfit(n_g, np.log(g), 1)
    n_e, t_e = points("seconds_expected")

    log_fci = lambda n: ln_a + b * n
    log_qpe = lambda n: ln_c + k * np.log(n)
    log_g2 = lambda n: np.minimum(ln_g0 + neg_alpha * n, 0.0)  # gamma^2 <= 1
    log_qpe_exp = lambda n: log_qpe(n) - log_g2(n)

    fit = dict(A=np.exp(ln_a), b=b, c=np.exp(ln_c), k=k,
               g0=np.exp(ln_g0), alpha=-neg_alpha,
               fci=lambda n: np.exp(log_fci(n)),
               qpe=lambda n: np.exp(log_qpe(n)),
               gamma2=lambda n: np.exp(log_g2(n)),
               qpe_exp=lambda n: np.exp(log_qpe_exp(n)),
               n_f=n_f, t_f=t_f, n_q=n_q, t_q=t_q, n_g=n_g, g=g, n_e=n_e, t_e=t_e)
    for tag, log_q in (("", log_qpe), ("_exp", log_qpe_exp)):
        nc = _crossover(log_fci, log_q)
        fit["n_cross" + tag] = nc
        fit["t_cross" + tag] = float(np.exp(log_fci(nc))) if nc else None
    return fit


def plot_fits(rows, spacing, output_path, log_scale):
    """Measured points, fitted curves, and the extrapolated FCI/QPE crossovers.

    Top panel: times. Bottom panel: the gamma^2 extrapolation that converts the
    single-run QPE curve into the expected (1/gamma^2 repetitions) curve.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fit = fit_scaling(rows)
    crosses = [x for x in (fit["n_cross"], fit["n_cross_exp"]) if x]
    n_max = max(fit["n_f"].max(), fit["n_q"].max())
    n = np.linspace(1.0, max(1.25 * max(crosses, default=0), n_max), 400)

    fig, (ax, ax_g) = plt.subplots(
        2, 1, figsize=(8, 6.5), sharex=True, layout="constrained",
        gridspec_kw=dict(height_ratios=[3, 1]))
    l_f, = ax.plot(fit["n_f"], fit["t_f"], "o", label="FCI (measured, this machine)")
    l_q, = ax.plot(fit["n_q"], fit["t_q"], "s", label="QPE, single run (projected)")
    l_e, = ax.plot(fit["n_e"], fit["t_e"], "D", ms=5,
                   label=r"QPE, expected $= t_\mathrm{run}/\gamma^2$ (projected)")
    ax.plot(n, fit["fci"](n), "-", color=l_f.get_color(),
            label=rf"FCI fit: ${fit['A']:.2g}\,e^{{{fit['b']:.3f}\,n}}$ s")
    ax.plot(n, fit["qpe"](n), "-", color=l_q.get_color(),
            label=rf"QPE fit: ${fit['c']:.3g}\,n^{{{fit['k']:.2f}}}$ s")
    ax.plot(n, fit["qpe_exp"](n), "--", color=l_e.get_color(),
            label=r"QPE expected: QPE fit $/\,\gamma^2$ fit")

    # Mark only the fair comparison: FCI vs. expected QPE time (t_run / gamma^2).
    nc, tc = fit["n_cross_exp"], fit["t_cross_exp"]
    if nc:
        ax.plot(nc, tc, "k*", ms=14, zorder=5,
                label=f"Crossover (expected): n ≈ {nc:.1f}, t ≈ {tc / 3600:.3g} h")
        ax.axvline(nc, color="k", ls=":", lw=1, alpha=0.6)
        ax.annotate(f"n ≈ {nc:.1f}\n{tc / 3600:.3g} h", (nc, tc), xytext=(8, -30),
                    textcoords="offset points", fontsize=8)

    if log_scale:
        ax.set_yscale("log")
        ax.grid(which="both", alpha=0.25)
    else:
        # The exponential blows past everything; cap the axis above the crossovers.
        t_cross = [t for t in (fit["t_cross"], fit["t_cross_exp"]) if t]
        ax.set_ylim(0, 3 * max(t_cross) if t_cross else 1.5 * fit["t_e"].max())
        ax.grid(alpha=0.25)
    ax.set(ylabel="Wall-clock time (s)",
           title=f"Linear hydrogen chains (STO-3G, spacing {spacing:g} Å): "
                 f"fitted scaling{' (log scale)' if log_scale else ''}")
    ax.yaxis.label.set_size(13)
    ax.title.set_size(13)
    ax.tick_params(labelsize=11)
    ax.legend(fontsize=10, loc="upper left")
    ax.text(0.99, 0.02,
            "Fits are least squares on log(value); curves beyond the last\n"
            "data point are extrapolations.",
            transform=ax.transAxes, fontsize=7, alpha=0.7, ha="right", va="bottom")

    l_g, = ax_g.plot(fit["n_g"], fit["g"], "o", color=l_e.get_color(),
                     label=r"$\gamma^2$ = |⟨HF|FCI⟩|² (measured)")
    ax_g.plot(n, fit["gamma2"](n), "--", color=l_g.get_color(),
              label=rf"fit: ${fit['g0']:.3f}\,e^{{-{fit['alpha']:.4f}\,n}}$")
    if fit["n_cross_exp"]:
        ax_g.axvline(fit["n_cross_exp"], color="k", ls=":", lw=1, alpha=0.4)
    ax_g.set(xlabel="Number of hydrogen atoms, n", ylabel=r"$\gamma^2$",
             xlim=(0, n[-1]), ylim=(0, 1.05))
    ax_g.grid(alpha=0.25)
    ax_g.xaxis.label.set_size(13)
    ax_g.yaxis.label.set_size(13)
    ax_g.tick_params(labelsize=11)
    ax_g.legend(fontsize=10, loc="lower left")
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return fit


def write_fit_plots(rows, spacing, out_dir):
    for log_scale, name in ((False, "hydrogen_chain_qpe_cost_fit.png"),
                            (True, "hydrogen_chain_qpe_cost_fit_log.png")):
        fit = plot_fits(rows, spacing, Path(out_dir) / name, log_scale)
    print(f"FCI      ~ {fit['A']:.3g} * exp({fit['b']:.4f} n) s")
    print(f"QPE run  ~ {fit['c']:.3g} * n^{fit['k']:.3f} s")
    print(f"gamma^2  ~ {fit['g0']:.4f} * exp(-{fit['alpha']:.5f} n)")
    for tag, what in (("", "single run"), ("_exp", "expected (/gamma^2)")):
        nc, tc = fit["n_cross" + tag], fit["t_cross" + tag]
        if nc:
            print(f"Crossover, QPE {what}: n ≈ {nc:.2f} (t ≈ {tc:.3g} s = {tc / 3600:.3g} h)")
        else:
            print(f"Crossover, QPE {what}: curves do not cross for n in [1, 500]")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--max-atoms", type=int, default=12)
    parser.add_argument("--spacing", type=float, default=0.74)
    parser.add_argument("--memory-limit-gb", type=float, default=4.0)
    parser.add_argument("--fci-repeats", type=int, default=3,
                        help="FCI kernel repeats; the median time is reported")
    parser.add_argument("--output-dir", type=Path, default=Path("."))
    parser.add_argument("--from-csv", type=Path, default=None,
                        help="skip the scan and replot from an existing CSV")
    args = parser.parse_args()

    if args.from_csv:
        rows = load_rows(args.from_csv)
        out = args.output_dir
        out.mkdir(parents=True, exist_ok=True)
        spacing = rows[0]["spacing_angstrom"]
        plot_costs(rows, spacing, out / "hydrogen_chain_qpe_cost.png")
        write_fit_plots(rows, spacing, out)
        return

    if args.max_atoms < 2 or args.max_atoms % 2:
        parser.error("--max-atoms must be an even integer >= 2")
    if not np.isfinite(args.spacing) or args.spacing <= 0:
        parser.error("--spacing must be positive and finite")
    if args.fci_repeats < 1:
        parser.error("--fci-repeats must be >= 1")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    rows = scan_chains(range(2, args.max_atoms + 1, 2), args.spacing,
                       args.output_dir / "hydrogen_chain_qpe_cost.csv",
                       args.memory_limit_gb, args.fci_repeats)
    plot_costs(rows, args.spacing, args.output_dir / "hydrogen_chain_qpe_cost.png")
    write_fit_plots(rows, args.spacing, args.output_dir)
    print(f"Saved hydrogen_chain_qpe_cost.csv/.png in {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
