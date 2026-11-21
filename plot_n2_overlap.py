"""Scan N2 bond lengths and plot squared RHF–FCI overlap in STO-3G.

Run: .venv/bin/python plot_n2_overlap.py
Outputs: n2_overlap.csv, n2_overlap.png, and n2_overlap_log.png.
Default scan: 89 points from 0.8 to 3.0 Angstrom (0.025 Angstrom spacing).
Only RHF and FCI are needed for this plot; CCSD(T) is not run.
"""

import argparse
import csv
import warnings
from pathlib import Path

import numpy as np
from pyscf import fci
from pyscf.fci import cistring

from compute_molecule import prepare_hartree_fock


def calculate_overlap(hf):
    """Return (FCI energy, squared HF overlap, S^2), or reject a bad solve."""
    if not hf.rhf_converged or not hf.rhf_stable:
        raise RuntimeError("RHF did not converge to an internally stable solution")
    mol, mf = hf.mol, hf.mf
    solver = fci.FCI(mol, mf.mo_coeff)
    fci.addons.fix_spin_(solver, ss=0)
    solver.conv_tol = 1e-10
    solver.max_cycle = 200
    energy, vector = solver.kernel()
    if not solver.converged:
        raise RuntimeError("FCI did not converge")
    n_orb = mf.mo_coeff.shape[1]
    s2, _ = solver.spin_square(vector, n_orb, mol.nelec)
    if abs(s2) > 0.1:
        raise RuntimeError(f"FCI state failed singlet check: <S^2>={s2:.6g}")
    if not np.isclose(np.linalg.norm(vector), 1, atol=1e-6, rtol=0):
        raise RuntimeError("FCI vector is not normalized")

    # Locate the actual occupied determinant instead of assuming index [0, 0].
    occupied = np.flatnonzero(mf.mo_occ > 0)
    if not np.allclose(mf.mo_occ[occupied], 2):
        raise ValueError("This overlap calculation requires closed-shell RHF")
    bits = sum(1 << int(i) for i in occupied)
    ia = cistring.str2addr(n_orb, mol.nelec[0], bits)
    ib = cistring.str2addr(n_orb, mol.nelec[1], bits)
    gamma_sq = float(abs(vector[ia, ib]) ** 2)
    return float(energy), gamma_sq, float(s2)


def scan_n2(bond_lengths, csv_path):
    """Scan in increasing distance, seeding each RHF from the previous density.

    Write each completed point immediately so partial data survives interruption.
    Failed convergence or spin checks stop the scan rather than plotting bad data.
    Internal RHF stability does not test stability against unrestricted solutions.
    """
    distances = np.asarray(bond_lengths, dtype=float)
    if (distances.ndim != 1 or distances.size == 0
            or not np.all(np.isfinite(distances)) or np.any(distances <= 0)
            or np.any(np.diff(distances) <= 0)):
        raise ValueError("Bond lengths must be positive, finite, and increasing")
    rows = []
    dm0 = None
    fields = ["bond_length_angstrom", "gamma_sq", "rhf_energy_hartree",
              "fci_energy_hartree", "fci_s2", "rhf_initially_stable", "rhf_stable"]
    with Path(csv_path).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for index, distance in enumerate(distances, start=1):
            print(f"[{index}/{len(distances)}] N2 r={distance:.4f} Å", flush=True)
            hf = prepare_hartree_fock(
                [("N", (0, 0, 0)), ("N", (0, 0, float(distance)))],
                basis="sto-3g", spin=0, dm0=dm0,
            )
            energy, gamma_sq, s2 = calculate_overlap(hf)
            row = dict(zip(fields, [float(distance), gamma_sq, hf.rhf_energy,
                                   energy, s2, hf.rhf_initially_stable, hf.rhf_stable]))
            writer.writerow(row)
            handle.flush()
            rows.append(row)
            dm0 = hf.dm_converged
            print(f"  gamma²={gamma_sq:.6f}  <S²>={s2:.6f}  "
                  f"RHF internally stable={hf.rhf_stable}", flush=True)
    return rows


def plot_overlap(rows, image_path, log_scale=False):
    # Save a standalone figure without requiring a GUI window.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
    overlap = np.array([r["gamma_sq"] for r in rows], dtype=float)
    if log_scale:
        # Zero cannot be represented on a log axis; leave gaps, not a fake floor.
        invalid = ~np.isfinite(overlap) | (overlap <= 0)
        if invalid.any():
            warnings.warn("Nonpositive/nonfinite overlaps omitted from log plot")
            overlap[invalid] = np.nan
        if not np.isfinite(overlap).any():
            raise ValueError("Log plot requires at least one positive finite overlap")
        ax.set_yscale("log")
    ax.plot([r["bond_length_angstrom"] for r in rows],
            overlap, "o-", color="#2459a6", markersize=3)
    ax.axvline(1.098, color="gray", linestyle="--", linewidth=1,
               label="Equilibrium reference (1.098 Å)")
    ax.set(xlabel=r"N$_2$ bond length (Å)",
           ylabel=r"$\gamma^2 = |\langle \mathrm{RHF} | \mathrm{FCI}\rangle|^2$",
           title=r"Hartree–Fock ground-state overlap for N$_2$ (STO-3G)"
                 + (" — logarithmic scale" if log_scale else ""))
    if not log_scale:
        ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.25, which="both")
    ax.legend()
    fig.savefig(image_path, dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=float, default=0.8, help="Start distance in Å")
    parser.add_argument("--stop", type=float, default=3.0, help="End distance in Å")
    parser.add_argument("--points", type=int, default=89,
                        help="Number of calculated bond lengths (default: 89)")
    parser.add_argument("--output-dir", type=Path, default=Path("."))
    args = parser.parse_args()
    if (args.points < 2 or not np.isfinite([args.start, args.stop]).all()
            or not 0 < args.start < args.stop):
        parser.error("Require at least 2 points and finite distances: 0 < start < stop")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "n2_overlap.csv"
    image_path = args.output_dir / "n2_overlap.png"
    log_image_path = args.output_dir / "n2_overlap_log.png"
    rows = scan_n2(np.linspace(args.start, args.stop, args.points), csv_path)
    plot_overlap(rows, image_path)
    plot_overlap(rows, log_image_path, log_scale=True)
    print(f"Saved {csv_path}, {image_path}, and {log_image_path}")


if __name__ == "__main__":
    main()
