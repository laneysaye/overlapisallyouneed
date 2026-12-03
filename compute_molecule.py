"""
compute_molecule.py

Single shared function for running RHF + FCI + CCSD(T) on a molecule and returning
all results needed for QPE-vs-classical cost comparisons.
"""

from __future__ import annotations  # allows list[...]/tuple[...] hints on Python 3.8

import platform
import statistics
import time
from dataclasses import dataclass, field
from math import comb
from typing import Any, Optional

import numpy as np
from pyscf import ao2mo, cc, fci as fcimod, gto, lib, scf
from pyscf.fci import cistring
from pyscf.soscf import newton_ah


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _get_hardware_info() -> tuple[str, int]:
    """
    Return (processor description, current pyscf thread count).
    """
    return platform.processor(), lib.num_threads()


def _rhf_internal_stability(mf) -> tuple[np.ndarray, bool]:
    """
    Return (mo_coeff, stable) from RHF internal stability analysis.

    Wraps mf.stability(). PySCF seeds its Davidson solver only from orbital
    rotations whose gradient is nonzero, so when *every* occ-vir gradient is
    exactly 0.0 (e.g. stretched H2/STO-3G, where the single sigma_g -> sigma_u
    rotation is symmetry-forbidden) it raises LinearDependencyError. In that
    case we diagonalize the (tiny) orbital Hessian densely instead, using the
    same stability threshold (-1e-5) and MO rotation as PySCF.
    """
    try:
        mo_new, _, stable, _ = mf.stability(return_status=True)
        return mo_new, bool(stable)
    except lib.exceptions.LinearDependencyError:
        pass

    _, hop, _ = newton_ah.gen_g_hop_rhf(mf, mf.mo_coeff, mf.mo_occ)
    n_rot = int(np.count_nonzero(mf.mo_occ > 0) * np.count_nonzero(mf.mo_occ == 0))
    # Same Hessian PySCF uses: hop(x).real * 2, symmetrized against round-off.
    hess = np.column_stack([hop(e).real * 2 for e in np.eye(n_rot)])
    w, v = np.linalg.eigh(0.5 * (hess + hess.T))
    if w[0] >= -1e-5:
        return mf.mo_coeff, True
    u = newton_ah.expmat(scf.hf.unpack_uniq_var(v[:, 0], mf.mo_occ))
    return mf.mo_coeff @ u, False


def _estimate_fci_memory(
    n_orb: int,
    n_alpha: int,
    n_beta: int,
    safety_factor: int = 20,
) -> tuple[int, float]:
    """
    Return (n_det, mem_gb) where mem_gb includes a safety multiplier for 
    Davidson subspace vectors stored in memory during the diagonalization.
    """
    n_det = comb(n_orb, n_alpha) * comb(n_orb, n_beta)
    mem_gb = n_det * 8 * safety_factor / 1e9
    return n_det, mem_gb


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class MoleculeResult:
    # Identifier
    label: str

    # RHF
    rhf_energy: float
    rhf_converged: bool
    rhf_initially_stable: bool   # True if first stability check passed
    rhf_stable: bool             # True if the *final* RHF is internally stable
    dm_converged: np.ndarray     # converged 1-RDM; use as dm0 for the next scan point

    # FCI (None when fci_skipped=True)
    fci_skipped: bool
    fci_det_count: Optional[int]
    fci_mem_estimate_gb: Optional[float]
    fci_energy: Optional[float]
    fci_s2: Optional[float]
    fci_spin_ok: bool
    gamma_sq: Optional[float]        # |<HF|FCI>|^2 = fcivec[0,0]^2
    fci_time_median: Optional[float] # median wall-clock seconds (kernel only)
    fci_repeats_actual: int

    # CCSD
    ccsd_converged: bool
    ccsd_energy: Optional[float]

    # CCSD(T)
    ccsd_t_energy: Optional[float]  # total energy = ccsd_energy + e_t
    ccsd_t_valid: bool              # False when CCSD did not converge

    # Hardware
    cpu_info: str
    n_threads: int

    # Orbital space / Hamiltonian for QPE resource estimation.
    # eri_mo is the full (n_orb,)*4 two-electron tensor in chemist notation
    # (pq|rs), built from the *final* (post-stability) mf.mo_coeff, i.e. the
    # same orbitals FCI and CCSD used. None when RHF did not converge.
    n_orb: int
    eri_mo: Optional[np.ndarray] = field(repr=False)

    # PySCF objects — present for downstream QPE resource estimation;
    # excluded from to_dict() so the result stays serializable.
    mol: Any = field(repr=False)
    mf: Any = field(repr=False)

    def to_dict(self) -> dict:
        """
        Return a JSON-serializable dict of all scalar fields.
        Excludes mol, mf, dm_converged, and eri_mo (not JSON-serializable).
        """
        skip = {"mol", "mf", "dm_converged", "eri_mo"}
        out = {}
        for f in self.__dataclass_fields__:
            if f in skip:
                continue
            v = getattr(self, f)
            # numpy scalars → Python native
            if isinstance(v, np.generic):
                v = v.item()
            out[f] = v
        return out


@dataclass
class HartreeFockResult:
    """HF determinant represented by mf.mo_coeff and mf.mo_occ, plus diagnostics.

    No exponentially sized state vector is constructed. dm_converged is the
    final density matrix, including the last iterate if RHF did not converge.
    """

    rhf_energy: float
    rhf_converged: bool
    rhf_initially_stable: bool
    rhf_stable: bool
    dm_converged: np.ndarray
    cpu_info: str
    n_threads: int
    mol: Any = field(repr=False)
    mf: Any = field(repr=False)


def prepare_hartree_fock(
    geometry: list[tuple[str, tuple[float, float, float]]],
    basis: str = "sto-3g",
    charge: int = 0,
    spin: int = 0,
    dm0: Optional[np.ndarray] = None,
    n_threads: Optional[int] = None,
    verbose: int = 0,
) -> HartreeFockResult:
    """Build a molecule and run RHF with internal stability checks.

    Coordinates are in Angstrom. The returned PySCF objects contain the
    orbitals and occupations for reuse in classical or QPE calculations.
    n_threads, when supplied, changes PySCF's global thread count.
    Callers must check rhf_converged and rhf_stable before using the result.
    """
    # --- Thread pinning -------------------------------------------------
    if n_threads is not None:
        lib.num_threads(n_threads)
    cpu_info, actual_threads = _get_hardware_info()

    # --- Build molecule -------------------------------------------------
    # symmetry=False is required: with symmetry on, PySCF's FCI uses
    # symmetry-adapted CI strings with a different index ordering, which
    # would break the fcivec[0,0] == HF coefficient identity.
    mol = gto.M(
        atom=geometry,
        basis=basis,
        charge=charge,
        spin=spin,
        unit="Angstrom",
        verbose=verbose,
        symmetry=False,
    )

    # --- RHF ------------------------------------------------------------
    mf = scf.RHF(mol)
    mf.kernel(dm0)

    rhf_initially_stable = False
    rhf_stable = False
    if mf.converged:
        # --- RHF stability analysis (up to 3 re-optimizations) -------------
        mo_new, stable_int = _rhf_internal_stability(mf)
        rhf_initially_stable = bool(stable_int)
        for _ in range(3):
            if stable_int:
                break
            dm = mf.make_rdm1(mo_new, mf.mo_occ)
            mf.kernel(dm)
            if not mf.converged:
                stable_int = False
                break
            mo_new, stable_int = _rhf_internal_stability(mf)
        rhf_stable = bool(stable_int)

    return HartreeFockResult(
        rhf_energy=float(mf.e_tot),
        rhf_converged=bool(mf.converged),
        rhf_initially_stable=rhf_initially_stable,
        rhf_stable=rhf_stable,
        dm_converged=mf.make_rdm1(),
        cpu_info=cpu_info,
        n_threads=actual_threads,
        mol=mol,
        mf=mf,
    )


def calculate_overlap(hf) -> tuple[float, float, float]:
    """Return (FCI energy, squared HF–FCI overlap, S²) for a closed-shell RHF result.

    Locates the HF determinant by its occupied-orbital bitstring (via cistring.str2addr)
    rather than assuming index [0, 0], which is incorrect when the occupied-MO string
    is not the lexicographically first CI string.
    """
    if not hf.rhf_converged or not hf.rhf_stable:
        raise RuntimeError("RHF did not converge to an internally stable solution")
    mol, mf = hf.mol, hf.mf
    solver = fcimod.FCI(mol, mf.mo_coeff)
    fcimod.addons.fix_spin_(solver, ss=0)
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

    occupied = np.flatnonzero(mf.mo_occ > 0)
    if not np.allclose(mf.mo_occ[occupied], 2):
        raise ValueError("This overlap calculation requires closed-shell RHF")
    bits = sum(1 << int(i) for i in occupied)
    ia = cistring.str2addr(n_orb, mol.nelec[0], bits)
    ib = cistring.str2addr(n_orb, mol.nelec[1], bits)
    gamma_sq = float(abs(vector[ia, ib]) ** 2)
    return float(energy), gamma_sq, float(s2)


# ---------------------------------------------------------------------------
# Main function
# ---------------------------------------------------------------------------

# Step-by-step flow:

#     START: you give it a molecule (atoms + positions)

#     STEP 1 — GET READY
#         Decide how many CPU cores to use, and write down what computer this is.
#         Turn the list of atoms into a molecule object the chemistry software understands.

#     STEP 2 — MAKE THE ROUGH FIRST GUESS (Hartree-Fock)
#         Solve for the approximate electron arrangement.
#         If you gave it a starting point from a previous run, begin there.
#         - Did it fail to settle on an answer?
#             YES → stop here; return a results card saying "this failed" with every
#                   later result left blank.
#         - It settled → keep going.

#     STEP 3 — DOUBLE-CHECK THE ROUGH GUESS
#         Ask: "Is this truly the lowest-energy rough guess, or did we get stuck on a
#         false answer?" Write down whether the first check passed. If it didn't, nudge
#         the solution and re-solve (up to 3 tries). Write down whether the final version
#         passes. Save the final answer so the next calculation can start from it.

#     STEP 4 — CHECK IF THE EXACT CALCULATION WILL FIT IN MEMORY
#         Count how many electron arrangements the exact method must consider. Estimate
#         how much memory that will need (with a generous safety margin).
#         - Too much memory? → print a warning, skip Step 5, leave exact results blank.
#         - It fits → keep going.

#     STEP 5 — COMPUTE THE EXACT ANSWER (FCI)
#         Tell the solver to look only for states where electrons are properly paired.
#         Solve for the exact energy, timing how long it takes. (Repeat several times if
#         asked and keep the median time.) Record:
#           • the exact energy
#           • how long it took
#           • whether the electrons really came out paired
#           • a sanity check that the answer's probabilities add up to 1
#           • gamma^2: how much the exact answer resembles the rough guess

#     STEP 6 — TRY THE CLASSICAL SHORTCUT (CCSD)
#         Starting from the rough guess, iteratively improve it. If it crashes or never
#         settles down, write "did not converge" instead of crashing.

#     STEP 7 — ADD THE FINAL CORRECTION (the "(T)" in CCSD(T))
#         Only if Step 6 worked: add a small extra correction to get the CCSD(T) energy.
#         If Step 6 failed, leave this blank.

#     STEP 8 — HAND BACK THE RESULTS CARD
#         All the energies, timings, gamma^2, and pass/fail flags, plus the raw molecule
#         and Hartree-Fock objects for the QPE teammate.

def compute_molecule(
    geometry: list[tuple[str, tuple[float, float, float]]],
    basis: str = "sto-3g",
    charge: int = 0,
    spin: int = 0,
    label: str = "",
    dm0: Optional[np.ndarray] = None,
    target_s2: float = 0.0,
    s2_tol: float = 0.1,
    max_ccsd_cycle: int = 200,
    fci_mem_limit_gb: float = 4.0,
    fci_mem_safety_factor: int = 20,
    fci_repeats: int = 1,
    n_threads: Optional[int] = None,
    verbose: int = 0,
) -> MoleculeResult:
    """
    Run RHF → stability analysis → FCI → CCSD(T) for a molecule and return
    all energies, overlaps, and timings in a MoleculeResult.

    Parameters
    ----------
    geometry
        Atom list in PySCF format, e.g. [("N", (0,0,0)), ("N", (0,0,1.098))].
        Coordinates are in Angstrom.
    basis
        Basis set name, default "sto-3g".
    charge, spin
        Molecular charge and 2S (spin multiplicity - 1). spin=0 → singlet.
    label
        Human-readable identifier stored in the result (e.g. "N2_r1.098").
    dm0
        Initial density matrix for RHF. Pass result.dm_converged from the
        previous scan point to avoid converging to a different solution.
    target_s2
        Expected <S^2> for the ground state (0.0 for singlets).
    s2_tol
        Maximum allowed deviation of fci_s2 from target_s2.
    max_ccsd_cycle
        Maximum CCSD iterations before recording non-convergence.
    fci_mem_limit_gb
        Skip FCI when estimated memory (with safety factor) exceeds this.
    fci_mem_safety_factor
        Multiplier applied to the raw CI vector size to account for Davidson
        subspace vectors. Default 20.
    fci_repeats
        Run the FCI kernel this many times and report the median wall-clock time.
        Use fci_repeats=3 or more for timing plots.
    n_threads
        Pin PySCF to this many threads. None = use the PySCF default.
    verbose
        PySCF verbosity (0 = silent).
    """
    hf = prepare_hartree_fock(
        geometry, basis=basis, charge=charge, spin=spin, dm0=dm0,
        n_threads=n_threads, verbose=verbose,
    )
    mol, mf = hf.mol, hf.mf
    cpu_info, actual_threads = hf.cpu_info, hf.n_threads
    rhf_initially_stable = hf.rhf_initially_stable
    rhf_stable = hf.rhf_stable
    dm_converged = hf.dm_converged

    if not mf.converged:
        print(
            f"[compute_molecule] Warning: RHF did not converge for '{label}'. "
            "Skipping FCI and CCSD(T)."
        )
        # Return early; downstream callers should handle this gracefully.
        return MoleculeResult(
            label=label,
            rhf_energy=float(mf.e_tot),
            rhf_converged=False,
            rhf_initially_stable=rhf_initially_stable,
            rhf_stable=rhf_stable,
            dm_converged=dm_converged,
            fci_skipped=True,
            fci_det_count=None,
            fci_mem_estimate_gb=None,
            fci_energy=None,
            fci_s2=None,
            fci_spin_ok=False,
            gamma_sq=None,
            fci_time_median=None,
            fci_repeats_actual=0,
            ccsd_converged=False,
            ccsd_energy=None,
            ccsd_t_energy=None,
            ccsd_t_valid=False,
            cpu_info=cpu_info,
            n_threads=actual_threads,
            n_orb=mf.mo_coeff.shape[1],
            eri_mo=None,
            mol=mol,
            mf=mf,
        )

    # --- MO-basis two-electron integrals (for QPE double factorization) --
    # mf already holds the final post-stability orbitals (prepare_hartree_fock),
    # so these match what FCI and CCSD use below.
    n_orb = mf.mo_coeff.shape[1]
    eri_mo = ao2mo.restore(1, ao2mo.kernel(mol, mf.mo_coeff), n_orb)

    # --- FCI memory estimate --------------------------------------------
    n_alpha, n_beta = mol.nelec
    n_det, mem_gb = _estimate_fci_memory(
        n_orb, n_alpha, n_beta, fci_mem_safety_factor
    )

    # --- FCI (skipped if over memory limit) -----------------------------
    fci_skipped = mem_gb > fci_mem_limit_gb
    if fci_skipped:
        print(
            f"[compute_molecule] Skipping FCI for '{label}': estimated memory "
            f"{mem_gb:.1f} GB (safety×{fci_mem_safety_factor}) > limit "
            f"{fci_mem_limit_gb:.1f} GB  ({n_det:,} determinants)"
        )
        fci_energy = fci_s2 = gamma_sq = fci_time_median = None
        fci_spin_ok = False
        fci_repeats_actual = 0
    else:
        cisolver = fcimod.FCI(mol, mf.mo_coeff)
        fcimod.addons.fix_spin_(cisolver, ss=target_s2)

        times = []
        for _ in range(fci_repeats):
            t0 = time.perf_counter()
            e_fci, fcivec = cisolver.kernel()
            times.append(time.perf_counter() - t0)

        fci_energy = float(e_fci)
        fci_time_median = statistics.median(times)
        fci_repeats_actual = fci_repeats

        s2, _ = cisolver.spin_square(fcivec, n_orb, mol.nelec)
        fci_s2 = float(s2)
        fci_spin_ok = abs(fci_s2 - target_s2) < s2_tol

        # fcivec[0,0] is the HF coefficient because:
        #   - symmetry=False keeps plain (C1) orbital ordering
        #   - PySCF orders MOs by energy ascending (default)
        #   - the occupied-MO string (bits 0..n_elec-1 set) is address 0
        #     in PySCF's CI string table
        if abs(np.linalg.norm(fcivec) - 1.0) > 1e-6:
            print(
                f"[compute_molecule] Warning: FCI vector not normalized for '{label}' "
                f"(norm = {np.linalg.norm(fcivec):.6f})"
            )
        gamma_sq = float(fcivec[0, 0] ** 2)

    # --- CCSD -----------------------------------------------------------
    mycc = cc.CCSD(mf)
    mycc.max_cycle = max_ccsd_cycle
    try:
        mycc.kernel()
    except Exception as exc:
        print(f"[compute_molecule] CCSD raised an exception for '{label}': {exc}")
        mycc.converged = False

    ccsd_converged = bool(mycc.converged)
    ccsd_energy = float(mycc.e_tot) if ccsd_converged else None

    # --- CCSD(T) --------------------------------------------------------
    if ccsd_converged:
        try:
            e_t = mycc.ccsd_t()
            ccsd_t_energy = float(mycc.e_tot + e_t)
            ccsd_t_valid = True
        except Exception as exc:
            print(f"[compute_molecule] CCSD(T) raised an exception for '{label}': {exc}")
            ccsd_t_energy = None
            ccsd_t_valid = False
    else:
        ccsd_t_energy = None
        ccsd_t_valid = False

    return MoleculeResult(
        label=label,
        rhf_energy=float(mf.e_tot),
        rhf_converged=bool(mf.converged),
        rhf_initially_stable=rhf_initially_stable,
        rhf_stable=rhf_stable,
        dm_converged=dm_converged,
        fci_skipped=fci_skipped,
        fci_det_count=n_det,
        fci_mem_estimate_gb=mem_gb,
        fci_energy=fci_energy,
        fci_s2=fci_s2,
        fci_spin_ok=fci_spin_ok,
        gamma_sq=gamma_sq,
        fci_time_median=fci_time_median,
        fci_repeats_actual=fci_repeats_actual,
        ccsd_converged=ccsd_converged,
        ccsd_energy=ccsd_energy,
        ccsd_t_energy=ccsd_t_energy,
        ccsd_t_valid=ccsd_t_valid,
        cpu_info=cpu_info,
        n_threads=actual_threads,
        n_orb=n_orb,
        eri_mo=eri_mo,
        mol=mol,
        mf=mf,
    )
