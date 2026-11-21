# overlapisallyouneed

CS191A final project comparing the cost of quantum phase estimation (QPE) against
classical methods (FCI and CCSD(T)) for molecular ground-state energies.

## Files

| File | Purpose |
|------|---------|
| `compute_molecule.py` | Core function used by all analyses. Runs RHF → FCI → CCSD(T) for a given molecule and returns energies, the HF overlap \|γ\|², wall-clock timings, and PySCF `mol`/`mf` objects for QPE resource estimation. |
| `test_compute_molecule.py` | pytest suite (20 tests) covering correctness, edge cases, and the HF-determinant indexing convention. |
| `test_script.py` | Scratch script for N₂ with CCSD/CCSD(T)/CCSDT using cc-pVDZ. Not part of the main analysis. |

## Usage

```python
from compute_molecule import compute_molecule

result = compute_molecule(
    geometry=[("N", (0, 0, 0)), ("N", (0, 0, 1.098))],
    label="N2_eq",
)

print(result.fci_energy)   # FCI ground-state energy (Ha)
print(result.gamma_sq)     # |<HF|FCI>|^2
print(result.ccsd_t_energy)

# Pass mol and mf to OpenFermion for QPE resource estimation
mol, mf = result.mol, result.mf
```

Pass `dm0=result.dm_converged` to seed the next point in a bond-length scan:

```python
dm0 = None
for r in bond_lengths:
    result = compute_molecule(geometry(..., r), dm0=dm0)
    dm0 = result.dm_converged
```

## Running tests

```bash
# Fast suite (~3 s)
pytest test_compute_molecule.py -v -m "not slow"

# Full suite including N₂ slow tests (~5 s)
pytest test_compute_molecule.py -v
```

## Dependencies

- PySCF >= 2.5
- NumPy
- pytest
