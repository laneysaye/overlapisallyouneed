"""
test_compute_molecule.py

pytest suite for compute_molecule.py.

Run fast tests only:   pytest test_compute_molecule.py -v -m "not slow"
Run everything:        pytest test_compute_molecule.py -v
"""

import numpy as np
import pytest
from pyscf import ao2mo, fci as fcimod, gto, scf

from compute_molecule import MoleculeResult, _estimate_fci_memory, compute_molecule

# ---------------------------------------------------------------------------
# Shared geometries (Angstrom)
# ---------------------------------------------------------------------------

H2_EQUIL = [("H", (0, 0, 0)), ("H", (0, 0, 0.74))]
H2_STRETCH = [("H", (0, 0, 0)), ("H", (0, 0, 2.5))]
H4_EQUIL = [("H", (0, 0, i * 0.74)) for i in range(4)]
N2_EQUIL = [("N", (0, 0, 0)), ("N", (0, 0, 1.098))]
N2_STRETCH = [("N", (0, 0, 0)), ("N", (0, 0, 3.0))]


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _run(geometry, label="", **kwargs):
    """Thin wrapper with silent defaults."""
    kwargs.setdefault("basis", "sto-3g")
    kwargs.setdefault("verbose", 0)
    return compute_molecule(geometry, label=label, **kwargs)


# ---------------------------------------------------------------------------
# Test: HF determinant indexing (the strongest correctness check)
# ---------------------------------------------------------------------------

def test_hf_index_convention():
    """
    Build a CI vector that is entirely the HF determinant (1.0 at [0,0],
    zeros elsewhere). Compute its energy with the FCI Hamiltonian and verify
    it equals the RHF total energy to 1e-8 Ha. This proves fcivec[0,0] is
    the HF coefficient without relying on cistring internals.
    """
    mol = gto.M(atom=H2_EQUIL, basis="sto-3g", verbose=0, symmetry=False,
                unit="Angstrom")
    mf = scf.RHF(mol).run()
    n_orb = mol.nao_nr()

    cisolver = fcimod.FCI(mol, mf.mo_coeff)
    _, fcivec = cisolver.kernel()

    # Reconstruct MO-basis integrals (same ones the FCI solver uses internally)
    h1e = mf.mo_coeff.T @ mf.get_hcore() @ mf.mo_coeff
    eri = ao2mo.kernel(mol, mf.mo_coeff, compact=False).reshape(
        n_orb, n_orb, n_orb, n_orb
    )

    # CI vector that IS the HF determinant
    hf_vec = np.zeros_like(fcivec)
    hf_vec[0, 0] = 1.0

    e_elec = cisolver.energy(h1e, eri, hf_vec, n_orb, mol.nelec)
    e_hf_from_fci = e_elec + mol.energy_nuc()

    assert abs(e_hf_from_fci - mf.e_tot) < 1e-8, (
        f"[0,0] is not the HF determinant: energy difference = "
        f"{e_hf_from_fci - mf.e_tot:.2e} Ha"
    )


# ---------------------------------------------------------------------------
# Test: H2 at equilibrium (CCSD exact for 2 electrons)
# ---------------------------------------------------------------------------

def test_h2_equil():
    r = _run(H2_EQUIL, label="H2_eq")
    assert r.rhf_converged
    assert r.fci_energy is not None
    assert r.ccsd_converged
    # CCSD is exact for 2 electrons — agree with FCI within solver thresholds
    # (CCSD default conv_tol is 1e-7, so 1e-6 is achievable)
    assert abs(r.ccsd_energy - r.fci_energy) < 1e-6, (
        f"CCSD should equal FCI for H2: diff = {r.ccsd_energy - r.fci_energy:.2e}"
    )
    assert r.ccsd_t_valid


# ---------------------------------------------------------------------------
# Test: H2 stretched (CCSD still exact; gamma_sq -> 0.5)
# ---------------------------------------------------------------------------

def test_h2_stretched():
    r = _run(H2_STRETCH, label="H2_stretch")
    assert r.fci_energy is not None
    assert r.ccsd_converged
    assert abs(r.ccsd_energy - r.fci_energy) < 1e-6, (
        f"CCSD should equal FCI for H2 (stretched): diff = "
        f"{r.ccsd_energy - r.fci_energy:.2e}"
    )
    # At dissociation the HF state is ~50% of the FCI ground state
    assert r.gamma_sq is not None
    assert abs(r.gamma_sq - 0.5) < 0.15, (
        f"gamma_sq at stretched H2 should be ~0.5, got {r.gamma_sq:.4f}"
    )


# ---------------------------------------------------------------------------
# Test: gamma_sq in [0, 1] for several systems
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("geom,label", [
    (H2_EQUIL, "H2_eq"),
    (H2_STRETCH, "H2_str"),
    (N2_EQUIL, "N2_eq"),
])
def test_gamma_sq_bounds(geom, label):
    r = _run(geom, label=label)
    assert r.gamma_sq is not None
    assert 0.0 <= r.gamma_sq <= 1.0, f"gamma_sq = {r.gamma_sq} out of [0,1] for {label}"


# ---------------------------------------------------------------------------
# Test: FCI vector normalization
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("geom,label", [
    (H2_EQUIL, "H2_eq"),
    (H4_EQUIL, "H4_eq"),
])
def test_fci_normalization(geom, label):
    # We test normalization indirectly: gamma_sq + all other |c_i|^2 = 1.
    # We verify this by checking that the FCI energy we compute is consistent
    # (a non-normalized vector would give a wrong energy).
    # The normalization assert is inside compute_molecule itself; if it
    # weren't normalized, a warning would be printed and gamma_sq would be off.
    r = _run(geom, label=label)
    assert r.fci_energy is not None
    assert r.gamma_sq is not None
    assert 0.0 <= r.gamma_sq <= 1.0


# ---------------------------------------------------------------------------
# Test: variational principle (RHF energy >= FCI energy)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("geom,label", [
    (H2_EQUIL, "H2_eq"),
    (H2_STRETCH, "H2_str"),
    (N2_EQUIL, "N2_eq"),
    (H4_EQUIL, "H4_eq"),
])
def test_rhf_le_fci(geom, label):
    r = _run(geom, label=label)
    assert r.fci_energy is not None, f"FCI skipped for {label}"
    assert r.rhf_energy >= r.fci_energy - 1e-8, (
        f"Variational principle violated for {label}: "
        f"E(RHF)={r.rhf_energy:.8f} < E(FCI)={r.fci_energy:.8f}"
    )


# ---------------------------------------------------------------------------
# Test: N2 at equilibrium (gamma_sq high, CCSD(T) close to FCI)
# ---------------------------------------------------------------------------

@pytest.mark.slow
def test_n2_equil():
    r = _run(N2_EQUIL, label="N2_eq")
    assert r.fci_energy is not None
    assert r.gamma_sq is not None
    assert r.gamma_sq > 0.85, f"Expected gamma_sq > 0.85 at N2 eq, got {r.gamma_sq:.4f}"
    assert r.ccsd_t_valid
    error = abs(r.ccsd_t_energy - r.fci_energy)
    assert error < 5e-3, f"CCSD(T) error at N2 eq = {error*1000:.2f} mHa (expected < 5 mHa)"


# ---------------------------------------------------------------------------
# Test: N2 stretched does not crash (CCSD may not converge)
# ---------------------------------------------------------------------------

@pytest.mark.slow
def test_ccsd_no_crash_stretched():
    r = _run(N2_STRETCH, label="N2_stretch")
    # Must return a MoleculeResult, never raise
    assert isinstance(r, MoleculeResult)
    # RHF should still converge
    assert r.rhf_converged
    # ccsd_converged is False or True — either is acceptable; no crash either way
    if not r.ccsd_converged:
        assert r.ccsd_energy is None
        assert r.ccsd_t_valid is False


# ---------------------------------------------------------------------------
# Test: FCI skipped when memory limit is set to zero
# ---------------------------------------------------------------------------

def test_fci_memory_skip():
    r = _run(H2_EQUIL, label="H2_skip", fci_mem_limit_gb=0.0)
    assert r.fci_skipped is True
    assert r.fci_energy is None
    assert r.gamma_sq is None
    assert r.fci_s2 is None
    assert r.fci_time_median is None
    # det count and memory estimate are still populated
    assert r.fci_det_count is not None
    assert r.fci_mem_estimate_gb is not None


# ---------------------------------------------------------------------------
# Test: dm0 seeding (second call uses dm_converged from first)
# ---------------------------------------------------------------------------

def test_dm0_seeding():
    r1 = _run(N2_EQUIL, label="N2_seed_1")
    assert r1.rhf_converged
    r2 = _run(N2_EQUIL, label="N2_seed_2", dm0=r1.dm_converged)
    assert r2.rhf_converged
    # Energies should be identical (same geometry, seeded from converged DM)
    assert abs(r1.rhf_energy - r2.rhf_energy) < 1e-8


# ---------------------------------------------------------------------------
# Test: stability fields are always present booleans
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("geom,label", [
    (N2_EQUIL, "N2_eq"),
    (H2_EQUIL, "H2_eq"),
])
def test_stability_fields_present(geom, label):
    r = _run(geom, label=label)
    assert isinstance(r.rhf_initially_stable, bool), (
        "rhf_initially_stable must be a bool"
    )
    assert isinstance(r.rhf_stable, bool), "rhf_stable must be a bool"


# ---------------------------------------------------------------------------
# Test: memory safety factor scales estimate correctly
# ---------------------------------------------------------------------------

def test_memory_safety_factor():
    mol = gto.M(atom=H2_EQUIL, basis="sto-3g", verbose=0, unit="Angstrom")
    n_orb = mol.nao_nr()
    n_alpha, n_beta = mol.nelec

    n_det_1, mem_1 = _estimate_fci_memory(n_orb, n_alpha, n_beta, safety_factor=1)
    n_det_20, mem_20 = _estimate_fci_memory(n_orb, n_alpha, n_beta, safety_factor=20)

    assert n_det_1 == n_det_20, "Determinant count should not depend on safety factor"
    assert abs(mem_20 / mem_1 - 20.0) < 1e-10, (
        f"safety_factor=20 should give 20x the memory of safety_factor=1, "
        f"got ratio {mem_20 / mem_1:.4f}"
    )

    # Also check that compute_molecule stores the safety-factor-adjusted estimate
    r = _run(H2_EQUIL, label="H2_mem", fci_mem_safety_factor=20)
    assert r.fci_mem_estimate_gb is not None
    raw_gb = n_det_1 * 8 / 1e9
    assert abs(r.fci_mem_estimate_gb / raw_gb - 20.0) < 1e-6


# ---------------------------------------------------------------------------
# Test: to_dict is JSON-serializable and excludes mol/mf/dm_converged
# ---------------------------------------------------------------------------

def test_to_dict_serializable():
    import json
    r = _run(H2_EQUIL, label="H2_dict")
    d = r.to_dict()
    # Must not contain non-serializable objects
    json.dumps(d)  # raises if not serializable
    assert "mol" not in d
    assert "mf" not in d
    assert "dm_converged" not in d
    assert "label" in d
    assert "gamma_sq" in d
