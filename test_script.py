from pyscf import gto, scf, cc

R = 2.5  # Å, equilibrium bond length
mol = gto.M(atom=f"N 0 0 0; N 0 0 {R}", basis="cc-pvdz", unit="Angstrom", verbose=0)
mf = scf.RHF(mol).run()
print(f"E(RHF)     = {mf.e_tot:.8f}")

frozen = 2  # freeze the two N 1s core orbitals

mycc = cc.CCSD(mf, frozen=frozen).run()
e_t = mycc.ccsd_t()
print(f"E(CCSD)    = {mycc.e_tot:.8f}")
print(f"E(CCSD(T)) = {mycc.e_tot + e_t:.8f}")

mycc3 = cc.CCSDT(mf, frozen=frozen)
mycc3.conv_tol = 1e-8          # default is 1e-7
mycc3.kernel()
assert mycc3.converged
print(f"E(CCSDT)   = {mycc3.e_tot:.8f}")