"""QPE resource estimate (Toffoli count + wall-clock) built on compute_molecule.

All classical inputs (RHF orbitals, MO integrals, |<HF|FCI>|^2, FCI/CCSD(T)
energies and timings) come from a single compute_molecule() call, so the QPE
estimate uses exactly the same orbitals and overlap as the classical runs.

Logical cost : double-factorized qubitization (von Burg et al. 2021) via
               openfermion.resource_estimates.df  -> T_QPE = ceil(pi*lam/(2 dE)) * C_walk
Physical cost: surface code + AutoCCZ magic-state factories (Gidney-Fowler)
               via openfermion.resource_estimates.surface_code_compilation

pip install "openfermion[resources]" pyscf
"""
from __future__ import annotations

import json
from typing import Optional

from openfermion.resource_estimates import df
from openfermion.resource_estimates.surface_code_compilation.physical_costing import (
    cost_estimator,
)

from compute_molecule import MoleculeResult, compute_molecule

D_E = 0.0016  # Ha, target phase-estimation precision (chemical accuracy)


def qpe_cost(
    result: MoleculeResult,
    thresh: float = 1e-4,
    error_rate: float = 1e-3,
    cycle_us: float = 1.0,
    dE: float = D_E,
    chi: int = 10,
    beta: int = 20,
) -> dict:
    """
    Estimate QPE cost for a molecule already processed by compute_molecule.

    Parameters
    ----------
    result
        Output of compute_molecule(). Must have rhf_converged=True.
    thresh
        Eigenvalue cutoff for the second (eigen-)factorization in DF.
    error_rate
        Physical error rate per gate for the surface-code estimate.
    cycle_us
        Surface-code cycle time in microseconds. openfermion assumes 1 us;
        the runtime is rescaled linearly for other values.
    dE
        Target phase-estimation precision (Ha).
    chi, beta
        Bits of precision for state preparation / Givens rotations in DF.

    Returns a JSON-serializable dict. Overlap-dependent fields
    (expected_*) are None when FCI was skipped or landed on the wrong spin.
    """
    if not result.rhf_converged or result.eri_mo is None:
        raise ValueError(f"RHF did not converge for '{result.label}'; cannot cost QPE.")

    # --- logical (Toffoli) cost: double factorization ---------------------
    _, LR, L, Lxi = df.factorize(result.eri_mo, thresh=thresh)
    lam = df.compute_lambda(result.mf, LR)
    n_spin_orb = 2 * result.n_orb
    # First call estimates the walk-step count; second call refines with it.
    step, _, _ = df.compute_cost(n_spin_orb, lam, dE, L, Lxi, chi=chi, beta=beta, stps=20000)
    step, toff, qubits = df.compute_cost(n_spin_orb, lam, dE, L, Lxi, chi=chi, beta=beta, stps=step)

    # --- physical cost (openfermion bakes in a 1 us code cycle) -----------
    best, _ = cost_estimator(qubits, toff, physical_error_rate=error_rate)
    t_run = best.duration.total_seconds() * cycle_us  # duration is linear in cycle time

    # --- overlap: expected repetitions = 1/|gamma|^2 -----------------------
    # Only trust gamma_sq when FCI ran and found the intended spin state.
    gamma2: Optional[float] = result.gamma_sq if result.fci_spin_ok else None

    return dict(
        label=result.label,
        n_orb=result.n_orb,
        df_rank_L=int(L),
        df_Lxi=int(Lxi),
        lam=float(lam),
        C_walk=int(step),
        toffoli_per_QPE=int(toff),
        logical_qubits=int(qubits),
        physical_qubits=int(best.physical_qubit_count),
        seconds_per_QPE=t_run,
        tau_toffoli_s=t_run / toff,  # effective seconds per Toffoli
        gamma2=gamma2,
        expected_toffolis=toff / gamma2 if gamma2 else None,
        seconds_expected=t_run / gamma2 if gamma2 else None,
        # classical reference values from the same compute_molecule run
        e_rhf=result.rhf_energy,
        e_fci=result.fci_energy,
        e_ccsd_t=result.ccsd_t_energy,
        fci_seconds=result.fci_time_median,
        fci_spin_ok=result.fci_spin_ok,
        rhf_stable=result.rhf_stable,
    )


def n2_geometry(r: float) -> list[tuple[str, tuple[float, float, float]]]:
    return [("N", (0.0, 0.0, 0.0)), ("N", (0.0, 0.0, r))]


if __name__ == "__main__":
    rows = []
    dm0 = None
    for r in (1.10, 1.6, 2.2):
        res = compute_molecule(n2_geometry(r), basis="sto-3g", label=f"N2_r{r:.2f}", dm0=dm0)
        dm0 = res.dm_converged  # seed the next scan point (keeps the same RHF branch)
        if not res.rhf_converged:
            print(f"{res.label}: RHF did not converge, skipping")
            continue
        out = qpe_cost(res)
        rows.append(out)
        print(f"{out['label']}: " + ", ".join(
            f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v}"
            for k, v in out.items() if k != "label"))

    with open("qpe_cost_results.json", "w") as fh:
        json.dump(rows, fh, indent=2)
