# overlapisallyouneed

CS191A final project comparing the cost of quantum phase estimation (QPE) against
classical methods (FCI and CCSD(T)) for molecular ground-state energies. All
calculations use PySCF in the STO-3G basis.

The central quantity is **γ²** — the squared overlap between the Hartree–Fock (HF)
reference determinant and the FCI ground state. It measures how "easy" a molecule is
for QPE: a large γ² means the HF state is a good starting point and fewer QPE
repetitions are needed to prepare the ground state.

---

## Repo layout

```
overlapisallyouneed/
├── compute_molecule.py              Core library used by all analyses
├── test_compute_molecule.py         pytest test suite (20 tests)
├── conftest.py                      Registers the pytest `slow` marker
│
├── plot_n2_overlap.py               Plot 1 — γ² vs. N₂ bond length
├── plot_hydrogen_chain_overlap.py   Plot 2 — γ² vs. H-chain atom count
├── plot_style.py                    Shared matplotlib style for report figures
├── QPE_cost.py                      QPE resource estimate (Toffolis, qubits, runtime)
│
├── data/                            Generated outputs (CSVs + PNGs)
│   ├── n2_overlap.csv / .png / _log.png
│   ├── hydrogen_chain_overlap.csv / .png   (single combined linear+log figure)
│   └── hydrogen_chain_fit.csv       Log-linear fit slopes per spacing
```

---

## Core library — `compute_molecule.py`

Runs the full RHF → FCI → CCSD(T) pipeline for any molecule and returns a
`MoleculeResult` dataclass containing every quantity the analyses need.

### What it computes

| Field | Description |
|-------|-------------|
| `rhf_energy` | Hartree–Fock total energy (Ha) |
| `rhf_converged` / `rhf_stable` | Convergence and stability flags |
| `fci_energy` | Exact FCI ground-state energy (Ha) |
| `gamma_sq` | \|⟨HF\|FCI⟩\|² — the HF–FCI overlap |
| `fci_s2` | ⟨S²⟩ of the FCI ground state |
| `fci_time_median` | Median wall-clock time for the FCI kernel |
| `ccsd_energy` | CCSD total energy (Ha) |
| `ccsd_t_energy` | CCSD(T) total energy (Ha) |
| `n_orb` | Number of spatial MOs used by FCI / CCSD / QPE |
| `eri_mo` | Full MO-basis two-electron integrals (pq\|rs), from the final post-stability orbitals (not in `to_dict()`) |
| `mol`, `mf` | PySCF objects used by `QPE_cost.py` for resource estimation |

### Basic usage

```python
from compute_molecule import compute_molecule

result = compute_molecule(
    geometry=[("N", (0, 0, 0)), ("N", (0, 0, 1.098))],
    label="N2_eq",
)

print(result.fci_energy)    # exact ground-state energy
print(result.gamma_sq)      # HF–FCI overlap squared
print(result.ccsd_t_energy) # CCSD(T) energy

# QPE resource estimate on the same orbitals / overlap
from QPE_cost import qpe_cost
print(qpe_cost(result)["expected_toffolis"])
```

### Bond-scan seeding

Pass `dm0=result.dm_converged` to seed each point from the previous one, which
prevents RHF from jumping to a different solution at stretched geometries:

```python
dm0 = None
for r in bond_lengths:
    result = compute_molecule(geometry_at(r), dm0=dm0)
    dm0 = result.dm_converged
```

### Key parameters

| Parameter | Default | Purpose |
|-----------|---------|---------|
| `basis` | `"sto-3g"` | Basis set |
| `dm0` | `None` | Seed density matrix for RHF (use for bond scans) |
| `fci_mem_limit_gb` | `4.0` | Skip FCI above this estimated memory usage |
| `fci_mem_safety_factor` | `20` | Multiplier for Davidson subspace overhead |
| `fci_repeats` | `1` | Repeat FCI kernel N times and report median time |
| `n_threads` | `None` | Pin PySCF thread count |

---

## Analysis scripts

Both scripts write their outputs to `data/` by default (pass `--output-dir` to change).

### `plot_n2_overlap.py` — γ² vs. N₂ bond length

Scans N₂ from 0.8 Å to 3.0 Å and plots how the HF–FCI overlap changes as the bond
stretches toward dissociation. RHF is seeded from the previous point at each step.
Figures use the shared style from `plot_style.py` (see Figure styling below).

```bash
python plot_n2_overlap.py --output-dir data/
# Options:
#   --start FLOAT     start distance in Å (default 0.8)
#   --stop  FLOAT     end distance in Å   (default 3.0)
#   --points INT      number of scan points (default 89)
```

Outputs: `n2_overlap.csv`, `n2_overlap.png`, `n2_overlap_log.png`

### `plot_hydrogen_chain_overlap.py` — γ² vs. H-chain length

Scans linear hydrogen chains H₂, H₄, … H₁₂ (up to `--max-atoms`) at two interatomic
spacings and fits a log-linear decay to γ².

```bash
python plot_hydrogen_chain_overlap.py --output-dir data/
# Options:
#   --max-atoms INT           largest chain (must be even, default 12)
#   --spacings FLOAT [FLOAT]  bond spacings in Å (default 0.74 1.5)
#   --memory-limit-gb FLOAT   skip FCI above this threshold (default 4.0)
#   --fit-min-atoms INT       smallest n included in log-linear fit (default 6)
```

Outputs: `hydrogen_chain_overlap.csv`, `hydrogen_chain_overlap.png`
(a single combined figure with linear and logarithmic panels),
`hydrogen_chain_fit.csv`

The figure shows γ² vs. chain length with linear scale (left panel) and log
scale with exponential fits over n ≥ `--fit-min-atoms` (right panel); each
spacing gets a distinct color and marker.

### Figure styling

Both plotting scripts import `plot_style.apply_report_style()`, which sets
shared rcParams: 10 pt base font, frameless legends, inward ticks, major-only
gridlines, and 300 dpi output. Figures are sized for a one-column report
(6.5 in wide single-panel, 10 in wide for the two-panel H-chain figure).
In-figure titles are intentionally omitted — descriptive text belongs in the
report captions.

### `QPE_cost.py` — QPE resource estimate

Takes a `MoleculeResult` and estimates the cost of QPE with double-factorized
qubitization (von Burg et al. 2021) plus a surface-code physical estimate
(Gidney–Fowler AutoCCZ factories), both via `openfermion.resource_estimates`.
Everything classical — orbitals, `eri_mo`, γ², FCI/CCSD(T) energies and timings —
comes from the same `compute_molecule` run, so the QPE and classical numbers are
directly comparable.

```bash
python QPE_cost.py   # N₂ scan at 1.10 / 1.6 / 2.2 Å → qpe_cost_results.json
```

```python
from compute_molecule import compute_molecule
from QPE_cost import qpe_cost

out = qpe_cost(compute_molecule(geometry, label="N2_eq"),
               thresh=1e-4,      # DF eigenvalue cutoff
               error_rate=1e-3,  # physical error rate
               cycle_us=1.0,     # surface-code cycle time (µs)
               dE=0.0016)        # target precision (Ha)
```

Key outputs: `lam` (DF 1-norm λ), `toffoli_per_QPE`, `logical_qubits`,
`physical_qubits`, `seconds_per_QPE`, and the overlap-adjusted
`expected_toffolis` / `seconds_expected` (= per-QPE cost / γ²). The overlap-adjusted
fields are `None` when FCI was skipped or `fci_spin_ok` is false.

> **Caveat:** at stretched N₂ (≈2.2 Å) the stability analysis finds a lower-energy
> RHF solution whose overlap with the FCI ground state is tiny (γ² ≈ 4×10⁻⁴ vs.
> ≈0.15 for the default RHF). Lower RHF energy does not imply a better QPE initial
> state; keep this in mind when interpreting stretched-geometry costs.

---

## Tests

```bash
# Fast suite (~3 s, skips slow N₂ tests)
pytest test_compute_molecule.py -v -m "not slow"

# Full suite (~5 s)
pytest test_compute_molecule.py -v
```

Name the test file explicitly: a bare `pytest` also collects `scratch/test_script.py`,
which is a script rather than a test and fails during collection. (`scratch/` is
local-only and not tracked in the repository.)

The test suite checks: HF-determinant indexing (via energy expectation value), CCSD
exactness for two-electron systems, γ² bounds, FCI normalization, the variational
principle, memory-skip behaviour, dm0 seeding, and stability flag presence.

---

## Dependencies

- PySCF >= 2.5
- NumPy
- SciPy
- Matplotlib
- pytest
- OpenFermion + JAX (only for `QPE_cost.py`; `openfermion.resource_estimates.df`
  silently exposes nothing if JAX is missing): `pip install openfermion jax`
