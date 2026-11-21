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
│
├── data/                            Generated outputs (CSVs + PNGs)
│   ├── n2_overlap.csv / .png / _log.png
│   ├── hydrogen_chain_overlap.csv / .png / _log.png
│   └── hydrogen_chain_fit.csv       Log-linear fit slopes per spacing
│
└── scratch/                         Early exploration scripts
    ├── h2.py                        Minimal RHF example for H₂
    └── test_script.py               N₂ CCSD / CCSD(T) / CCSDT scratch run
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
| `mol`, `mf` | PySCF objects for the QPE teammate's resource estimation |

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

# Pass to the QPE teammate
mol, mf = result.mol, result.mf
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

Outputs: `hydrogen_chain_overlap.csv`, `hydrogen_chain_overlap.png`,
`hydrogen_chain_overlap_log.png`, `hydrogen_chain_fit.csv`

---

## Tests

```bash
# Fast suite (~3 s, skips slow N₂ tests)
pytest test_compute_molecule.py -v -m "not slow"

# Full suite (~5 s)
pytest test_compute_molecule.py -v
```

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
