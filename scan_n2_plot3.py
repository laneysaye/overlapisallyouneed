"""Scan N₂ bond lengths: CCSD(T) error and expected QPE runtime (Plot 3 data).

Run: .venv/bin/python scan_n2_plot3.py --output-dir data/
Writes data/n2_plot3.csv.

Calls compute_molecule() (RHF → FCI → CCSD(T)) then qpe_cost() at each
bond length, seeding each RHF from the previous converged density to stay on
the same RHF branch. Designed to feed plot_n2_cost_comparison.py.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from compute_molecule import compute_molecule
from QPE_cost import qpe_cost

FIELDS = [
    "bond_length_angstrom",
    "fci_energy_hartree",
    "ccsd_t_energy_hartree",
    "ccsd_t_error_mHa",
    "gamma2",
    "seconds_per_QPE",
    "seconds_expected",
    "rhf_stable",
    "status",
]


def n2_geometry(r: float) -> list[tuple[str, tuple[float, float, float]]]:
    return [("N", (0.0, 0.0, 0.0)), ("N", (0.0, 0.0, r))]


def scan_n2(bond_lengths: np.ndarray, csv_path: Path) -> list[dict]:
    """Sequential scan with dm0 seeding; writes each row immediately."""
    rows: list[dict] = []
    dm0 = None
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        for index, r in enumerate(bond_lengths, start=1):
            print(f"[{index}/{len(bond_lengths)}] N₂ r={r:.4f} Å", flush=True)
            res = compute_molecule(
                n2_geometry(r), basis="sto-3g", label=f"N2_r{r:.4f}", dm0=dm0,
            )
            row: dict = dict.fromkeys(FIELDS)
            row["bond_length_angstrom"] = float(r)
            row["rhf_stable"] = res.rhf_stable

            if not res.rhf_converged:
                row["status"] = "rhf_not_converged"
            else:
                row["fci_energy_hartree"] = res.fci_energy

                # CCSD(T) error — independent of QPE costing
                if res.ccsd_t_energy is not None and res.fci_energy is not None:
                    row["ccsd_t_energy_hartree"] = res.ccsd_t_energy
                    row["ccsd_t_error_mHa"] = abs(res.ccsd_t_energy - res.fci_energy) * 1000

                # QPE cost — independent of CCSD(T)
                try:
                    cost = qpe_cost(res)
                    row["gamma2"] = cost["gamma2"]
                    row["seconds_per_QPE"] = cost["seconds_per_QPE"]
                    row["seconds_expected"] = cost["seconds_expected"]
                except ValueError as exc:
                    print(f"  QPE costing failed: {exc}", flush=True)

                # Overall status reflects the worst failure
                if res.ccsd_t_energy is None or res.fci_energy is None:
                    row["status"] = "ccsd_t_failed"
                elif not res.fci_spin_ok:
                    row["status"] = "fci_wrong_spin"
                elif row.get("seconds_expected") is None:
                    row["status"] = "qpe_cost_failed"
                else:
                    row["status"] = "ok"

            writer.writerow(row)
            handle.flush()
            rows.append(row)
            dm0 = res.dm_converged
            print(
                f"  status={row['status']}  γ²={row.get('gamma2')}  "
                f"CCSD(T) err={row.get('ccsd_t_error_mHa')} mHa  "
                f"QPE_expected={row.get('seconds_expected')} s",
                flush=True,
            )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--start", type=float, default=0.8, help="Start bond length (Å)")
    parser.add_argument("--stop", type=float, default=3.0, help="End bond length (Å)")
    parser.add_argument("--points", type=int, default=89, help="Number of scan points")
    parser.add_argument("--output-dir", type=Path, default=Path("."))
    args = parser.parse_args()
    if args.points < 2 or not (0 < args.start < args.stop):
        parser.error("Require --points >= 2 and 0 < start < stop")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    bond_lengths = np.linspace(args.start, args.stop, args.points)
    rows = scan_n2(bond_lengths, args.output_dir / "n2_plot3.csv")
    n_ok = sum(1 for r in rows if r["status"] == "ok")
    print(f"\nDone: {n_ok}/{len(rows)} points fully OK — "
          f"{args.output_dir / 'n2_plot3.csv'}")


if __name__ == "__main__":
    main()
