"""QPE resource estimate (Toffoli count + wall-clock) built on compute_molecule.

All classical inputs (RHF orbitals, MO integrals, |<HF|FCI>|^2, FCI/CCSD(T)
energies and timings) come from a single compute_molecule() call, so the QPE
estimate uses exactly the same orbitals and overlap as the classical runs.

Logical cost : double-factorized qubitization (von Burg et al. 2021) via
               openfermion.resource_estimates.df  -> T_QPE = ceil(pi*lam/(2 dE)) * C_walk
Physical cost: surface code + AutoCCZ magic-state factories (Gidney-Fowler)
               via openfermion.resource_estimates.surface_code_compilation

pip install openfermion pyscf   (jax is NOT required, see below)
"""
from __future__ import annotations

import json
from typing import Optional

import numpy as np

# openfermion.resource_estimates hides df.factorize / df.compute_lambda behind a
# package-level "is jax installed?" guard, although the DF code itself is pure
# numpy. jaxlib has no wheels for Python 3.8 on macOS, so import the submodules
# directly and compute lambda locally (_df_lambda) instead of via
# df.compute_lambda, whose pyscf_to_cas helper sits behind the same guard.
from openfermion.resource_estimates.df import compute_cost_df as _df_cost_module
from openfermion.resource_estimates.df.factorize_df import factorize as _df_factorize
from openfermion.resource_estimates.surface_code_compilation.physical_costing import (
    cost_estimator,
)

# openfermion's QROM cost QR(L, M) minimizes L/2^k + M(2^k - 1) over integer
# k, seeded from k* = 0.5*log2(L/M), but calls sys.exit() when k* < 0 (table
# shorter than its output width, true for small H chains). The minimum over
# k >= 0 is then simply k = 0 (plain QROM, cost L). Patch only that branch;
# when L >= M openfermion's own code runs unchanged.
_of_QR = _df_cost_module.QR


def _QR_allow_small(L: int, M1: int) -> tuple[int, int]:
    if L < M1:
        return 0, int(L)
    return _of_QR(L, M1)


_df_cost_module.QR = _QR_allow_small

from compute_molecule import MoleculeResult, compute_molecule

D_E = 0.0016  # Ha, target phase-estimation precision (chemical accuracy)


def _df_lambda(h1: np.ndarray, eri: np.ndarray, df_factors: np.ndarray) -> float:
    """
    lambda for the DF Hamiltonian (von Burg et al.), same formula as
    openfermion.resource_estimates.df.compute_lambda. With all orbitals active,
    its pyscf_to_cas(mf) returns exactly h1 = C^T h_core C and the full MO ERIs.
    """
    T = h1 - 0.5 * np.einsum("illj->ij", eri) + np.einsum("llij->ij", eri)
    lambda_T = np.sum(np.abs(np.linalg.eigvalsh(T)))
    lambda_F = sum(
        0.25 * np.sum(np.abs(np.linalg.eigvalsh(df_factors[:, :, k]))) ** 2
        for k in range(df_factors.shape[2])
    )
    return float(lambda_T + lambda_F)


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
    _, LR, L, Lxi = _df_factorize(result.eri_mo, thresh=thresh)
    mo = result.mf.mo_coeff
    h1_mo = mo.T @ result.mf.get_hcore() @ mo
    lam = _df_lambda(h1_mo, result.eri_mo, LR)
    n_spin_orb = 2 * result.n_orb
    # First call estimates the walk-step count; second call refines with it.
    # openfermion's QROM costing calls sys.exit() (not raise) when the DF rank
    # L is too small for its model, e.g. H2/STO-3G; turn that into a normal error.
    try:
        step, _, _ = _df_cost_module.compute_cost(n_spin_orb, lam, dE, L, Lxi, chi=chi, beta=beta, stps=20000)
        step, toff, qubits = _df_cost_module.compute_cost(n_spin_orb, lam, dE, L, Lxi, chi=chi, beta=beta, stps=step)
    except SystemExit as exc:
        raise ValueError(
            f"openfermion DF costing rejected '{result.label}' (L={L}): {exc}"
        ) from None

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
