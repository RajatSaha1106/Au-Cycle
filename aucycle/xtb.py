"""
Thin layer over tblite (GFN2-xTB / GFN1-xTB) for the gold cycle:
  * single points with ALPB(CH2Cl2) implicit solvent (closest available to DCE)
  * geometry optimisation with optional harmonic distance restraints
    (used for relaxed scans along a bond-forming / bond-breaking coordinate)
All energies returned in kcal/mol, coordinates in Angstrom.
"""
from __future__ import annotations
import numpy as np
from scipy.optimize import minimize
from tblite.interface import Calculator

BOHR = 0.52917721067          # Angstrom per bohr
HARTREE = 627.509474          # kcal/mol per hartree
SOLVENT = "ch2cl2"            # ALPB parameters for 1,2-dichloroethane are not shipped; CH2Cl2 is the closest


def _calc(method, numbers, pos_bohr, charge, uhf=0, solvent=SOLVENT):
    c = Calculator(method, numbers, pos_bohr, charge=float(charge), uhf=uhf)
    c.set("verbosity", 0)
    c.set("max-iter", 250)
    if solvent:
        c.add("alpb-solvation", solvent)
    return c


def singlepoint(numbers, pos, charge, method="GFN2-xTB", uhf=0, solvent=SOLVENT, props=False):
    """pos in Angstrom. Returns energy (kcal/mol) and optionally the tblite result."""
    c = _calc(method, numbers, np.asarray(pos) / BOHR, charge, uhf, solvent)
    r = c.singlepoint()
    e = r.get("energy") * HARTREE
    return (e, r) if props else e


def optimize(numbers, pos, charge, restraints=(), method="GFN2-xTB", uhf=0, solvent=SOLVENT,
             maxiter=400, gtol=6e-4, k_restr=0.6):
    """L-BFGS optimisation. restraints: iterable of (i, j, target_distance_A).
    Returns (pos_A, energy_kcal_without_restraint, converged)."""
    numbers = np.asarray(numbers)
    x0 = np.asarray(pos, float).ravel() / BOHR
    calc = _calc(method, numbers, x0.reshape(-1, 3), charge, uhf, solvent)
    state = {}

    def fg(x):
        X = x.reshape(-1, 3)
        calc.update(positions=X)
        r = calc.singlepoint()
        e, g = r.get("energy"), r.get("gradient").copy()
        state["e"] = e
        for i, j, d0 in restraints:
            v = X[i] - X[j]; d = np.linalg.norm(v); d0b = d0 / BOHR
            e += k_restr * (d - d0b) ** 2
            gi = 2 * k_restr * (d - d0b) * v / d
            g[i] += gi; g[j] -= gi
        return e, g.ravel()

    try:
        res = minimize(fg, x0, jac=True, method="L-BFGS-B",
                       options=dict(maxiter=maxiter, gtol=gtol, maxcor=30))
        x, ok = res.x, bool(res.success) or res.nit >= maxiter * 0.98
    except Exception:          # SCF failure on a bad intermediate geometry
        return None, np.nan, False
    fg(x)
    return x.reshape(-1, 3) * BOHR, state["e"] * HARTREE, ok


def relaxed_scan(numbers, pos, charge, i, j, targets, method="GFN2-xTB", maxiter=250):
    """Relaxed scan of distance i-j through `targets` (A), each point started from the last.
    Returns list of (target, energy_kcal, pos)."""
    out, cur = [], np.asarray(pos, float)
    for d in targets:
        p, e, _ = optimize(numbers, cur, charge, restraints=[(i, j, d)], method=method, maxiter=maxiter)
        if p is None:
            out.append((d, np.nan, cur)); continue
        out.append((d, e, p)); cur = p
    return out
