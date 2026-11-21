from pyscf import gto, scf

# Hydrogen molecule; coordinates are in angstroms.
molecule = gto.M(
    atom="H 0 0 0; H 0 0 0.74",
    basis="sto-3g",
    unit="Angstrom",
)

calculation = scf.RHF(molecule)
energy = calculation.kernel()

print(f"Converged: {calculation.converged}")
print(f"Total energy: {energy:.8f} Hartree")
