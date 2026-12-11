"""
Compute the GFN2-xTB energy landscape and descriptors of one catalytic cycle:
ligand L, aryl iodide ArI, alkenol -> Ar-CH2-oxacycle.

Step energies (kcal/mol, ALPB(CH2Cl2)):
  dE_OA  = E(I1) - E(I0) - E(ArI)
  dE_LX  = E(I2) + E(AgI) - E(I1) - E(Ag+) - E(alkenol)   iodide abstraction + alkene binding
           (molecular AgI; the AgI lattice energy is a constant for every cycle and is left out)
  dE_ATT = E(I3) + E(BH+) - E(I2) - E(B)               anti-attack of OH + deprotonation (B = pyridine model base)
  dE_RE  = E(I0) + E(product) - E(I3)

Barriers (relaxed scans; the highest point along the coordinate, minus the starting state):
  OA  : scanned backwards from I1 by shortening C(ipso)...I; forward barrier = reverse barrier + dE_OA
  ATT : in I2, shortening O...C(internal)
  RE  : in I3, shortening C(ipso)...C(H2)
Scans are an upper-bound estimate of the true saddle at this level; good enough for ranking,
and the quantity the machine-learning model is asked to reproduce cheaply.
"""
from __future__ import annotations
import itertools, json, os, time
import numpy as np
from rdkit import Chem
from . import build as B
from .xtb import optimize, singlepoint, relaxed_scan

MODEL_BASE = "c1ccncc1"              # pyridine stands in for the inorganic base: constant offset
CACHE_DIR = os.environ.get("AUCYCLE_CACHE", "cache")
os.makedirs(CACHE_DIR, exist_ok=True)


def _cache(key):
    return os.path.join(CACHE_DIR, key.replace("/", "_").replace(" ", "_").replace(",", "") + ".json")


def cached(key, fn):
    f = _cache(key)
    if os.path.exists(f):
        return json.load(open(f))
    out = fn(); json.dump(out, open(f, "w")); return out


def _opt_organic(smiles, charge=0, uhf=0):
    m = B.organic(smiles)
    z, x = B.numbers_positions(m)
    p, e, ok = optimize(z, x, charge, uhf=uhf)
    return m, z, p, e


def organic_energy(smiles, charge=0, uhf=0):
    return cached(f"org_{smiles}_{charge}_{uhf}", lambda: {"E": _opt_organic(smiles, charge, uhf)[3]})["E"]


def atom_energy(sym, charge=0, uhf=0):
    z = {"I": 53, "Br": 35}[sym]
    return cached(f"atom_{sym}_{charge}_{uhf}",
                  lambda: {"E": singlepoint(np.array([z]), np.zeros((1, 3)), charge, uhf=uhf)})["E"]


# ------------------------------------------------------------------ geometry helpers
def dist(p, i, j):
    return float(np.linalg.norm(p[i] - p[j]))


def angle_sum_planarity(p, au, nbrs):
    """Sum of the four smallest L-Au-L angles: 360 for perfect square planar."""
    ang = []
    for i, j in itertools.combinations(nbrs, 2):
        v1, v2 = p[i] - p[au], p[j] - p[au]
        ang.append(np.degrees(np.arccos(np.clip(v1 @ v2 / np.linalg.norm(v1) / np.linalg.norm(v2), -1, 1))))
    return float(sum(sorted(ang)[:4]))


BONDI = {1: 1.20, 6: 1.70, 7: 1.55, 8: 1.52, 9: 1.47, 15: 1.80, 16: 1.80, 17: 1.75, 35: 1.85, 53: 1.98}


def buried_volume(z, p, au, ligand_atoms, radius=3.5, scale=1.17, step=0.1):
    """%V_bur of the ligand in a 3.5 A sphere around Au (Cavallo's definition, H included)."""
    g = np.arange(-radius, radius + step, step)
    X, Y, Z = np.meshgrid(g, g, g, indexing="ij")
    pts = np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1)
    pts = pts[(pts ** 2).sum(1) <= radius ** 2] + p[au]
    occ = np.zeros(len(pts), bool)
    for a in ligand_atoms:
        r = BONDI.get(int(z[a]), 1.8) * scale
        occ |= ((pts - p[a]) ** 2).sum(1) <= r * r
    return 100.0 * occ.mean()


def charges(z, p, charge):
    e, r = singlepoint(z, p, charge, props=True)
    return r.get("charges"), r


# ------------------------------------------------------------------ the states
def state_I0(lig_name):
    def fn():
        L = B.LIGANDS[lig_name]
        mh, idx, _ = B.assemble(L, [])
        z, x = B.numbers_positions(mh)
        p, e, ok = optimize(z, x, 1)
        # hemilability at Au(I): pull N off to 3.8 A, relax everything else
        pk, ek, _ = optimize(z, p, 1, restraints=[(idx["Au"], idx["N"], 3.8)])
        q, _ = charges(z, p, 1)
        nlig = Chem.MolFromSmiles(L).GetNumAtoms()
        lig_atoms = [a.GetIdx() for a in mh.GetAtoms() if a.GetIdx() != idx["Au"]]
        return dict(E=e, ok=ok, d_AuN=dist(p, idx["Au"], idx["N"]), d_AuP=dist(p, idx["Au"], idx["P"]),
                    hemi_I=ek - e, q_Au=float(q[idx["Au"]]),
                    vbur=buried_volume(z, p, idx["Au"], lig_atoms))
    return cached(f"I0_{lig_name}", fn)


def state_I1(lig_name, arx_name, scan=True):
    def fn():
        L, arx = B.LIGANDS[lig_name], B.ARYL_IODIDES[arx_name]
        ar, ipso = B.aryl_fragment(arx)
        mh, idx, offs = B.assemble(L, [(ar, [ipso]), (Chem.MolFromSmiles("[I-]"), [0])])
        z, x = B.numbers_positions(mh)
        p, e, ok = optimize(z, x, 1)
        au, cI, iI = idx["Au"], offs[0] + ipso, offs[1]
        pk, ek, _ = optimize(z, p, 1, restraints=[(au, idx["N"], 3.8)])
        q, _ = charges(z, p, 1)
        lig_atoms = list(range(offs[0])); lig_atoms.remove(au)
        # reverse OA scan: bring C(ipso) and I together
        d0 = dist(p, cI, iI)
        es = [s[1] for s in relaxed_scan(z, p, 1, cI, iI, np.linspace(d0 - 0.25, 2.15, 6), maxiter=200)] if scan else [e]
        return dict(E=e, ok=ok, d_AuN=dist(p, au, idx["N"]), d_AuP=dist(p, au, idx["P"]),
                    d_AuC=dist(p, au, cI), d_AuI=dist(p, au, iI), hemi_III=ek - e,
                    q_Au=float(q[au]), q_Cipso=float(q[cI]),
                    planarity=angle_sum_planarity(p, au, [idx["N"], idx["P"], cI, iI]),
                    vbur=buried_volume(z, p, au, lig_atoms),
                    rev_OA_barrier=float(np.nanmax(es) - e), scan_OA=[float(v - e) for v in es])
    return cached(f"I1_{lig_name}_{arx_name}" + ("" if scan else "_noscan"), fn)


def _alkenol_eta2(alkenol):
    m = Chem.RWMol(Chem.MolFromSmiles(alkenol))
    c1, c2, o = (B._mapidx(m, k) for k in (1, 2, 3))
    m.GetBondBetweenAtoms(c1, c2).SetBondType(Chem.BondType.SINGLE)
    m = m.GetMol(); Chem.SanitizeMol(m)
    return m, c1, c2, o


def state_I2(lig_name, arx_name, alk_name, scan=True):
    def fn():
        L, arx = B.LIGANDS[lig_name], B.ARYL_IODIDES[arx_name]
        al = B.ALKENOLS[alk_name][0]
        ar, ipso = B.aryl_fragment(arx)
        alm, c1, c2, o = _alkenol_eta2(al)
        mh, idx, offs = B.assemble(L, [(ar, [ipso]), (alm, [c1, c2])])
        z, x = B.numbers_positions(mh)
        p, e, ok = optimize(z, x, 2)
        au, C1, C2, O = idx["Au"], offs[1] + c1, offs[1] + c2, offs[1] + o
        q, _ = charges(z, p, 2)
        d0 = dist(p, O, C2)
        # approach in <=0.5 A steps while the OH is far away (a single jump strands the chain in a
        # strained geometry), then six points from 3.0 to 1.5 A across the attack
        far = list(np.arange(d0 - 0.5, 3.2, -0.5)) if d0 > 3.7 else []
        es = [s[1] for s in relaxed_scan(z, p, 2, O, C2, far + list(np.linspace(min(d0, 3.2) - 0.2, 1.50, 6)), maxiter=200)] if scan else [e]
        return dict(E=e, ok=ok, d_AuN=dist(p, au, idx["N"]), d_AuC1=dist(p, au, C1), d_AuC2=dist(p, au, C2),
                    slip=dist(p, au, C2) - dist(p, au, C1), d_OC2=d0, q_Au=float(q[au]),
                    q_C2=float(q[C2]), ATT_barrier=float(np.nanmax(es) - e), scan_ATT=[float(v - e) for v in es])
    return cached(f"I2_{lig_name}_{arx_name}_{alk_name}" + ("" if scan else "_noscan"), fn)


def state_I3(lig_name, arx_name, alk_name, scan=True):
    def fn():
        L, arx = B.LIGANDS[lig_name], B.ARYL_IODIDES[arx_name]
        al = B.ALKENOLS[alk_name][0]
        ar, ipso = B.aryl_fragment(arx)
        alk, cc = B.alkyl_fragment(al)
        mh, idx, offs = B.assemble(L, [(ar, [ipso]), (alk, [cc])])
        z, x = B.numbers_positions(mh)
        p, e, ok = optimize(z, x, 1)
        au, cA, cB = idx["Au"], offs[0] + ipso, offs[1] + cc
        q, _ = charges(z, p, 1)
        d0 = dist(p, cA, cB)
        es = [s[1] for s in relaxed_scan(z, p, 1, cA, cB, np.linspace(d0 - 0.2, 1.55, 6), maxiter=200)] if scan else [e]
        return dict(E=e, ok=ok, d_AuN=dist(p, au, idx["N"]), d_AuCar=dist(p, au, cA), d_AuCalk=dist(p, au, cB),
                    d_CC=d0, q_Au=float(q[au]), RE_barrier=float(np.nanmax(es) - e),
                    scan_RE=[float(v - e) for v in es])
    return cached(f"I3_{lig_name}_{arx_name}_{alk_name}" + ("" if scan else "_noscan"), fn)


def arx_props(arx_name):
    def fn():
        smi = B.ARYL_IODIDES[arx_name]
        clean = Chem.MolToSmiles(Chem.MolFromSmiles(smi.replace(":1]", "]").replace(":2]", "]")))
        m, z, p, e = _opt_organic(clean)
        # aryl radical: remove I and leave the ipso carbon with one fewer H
        mr = Chem.RWMol(Chem.AddHs(Chem.MolFromSmiles(clean)))
        mr.RemoveAtom([a.GetIdx() for a in mr.GetAtoms() if a.GetSymbol() == "I"][0])
        zr = np.array([a.GetAtomicNum() for a in mr.GetAtoms()])
        keep = [i for i in range(len(z)) if z[i] != 53]
        pr, er, _ = optimize(zr, p[keep], 0, uhf=1)
        bde = er + atom_energy("I", 0, 1) - e
        q, r = charges(z, p, 0)
        eps, occ = r.get("orbital-energies"), r.get("orbital-occupations")
        lumo = float(eps[occ < 0.5].min() * 27.2114)
        ipso = [nb.GetIdx() for nb in m.GetAtomWithIdx(int(np.where(z == 53)[0][0])).GetNeighbors()][0]
        return dict(E=e, BDE_CI=bde, q_ipso=float(q[ipso]), q_I=float(q[z == 53][0]), lumo=lumo, smiles=clean)
    return cached(f"ArI_{arx_name}", fn)


def alkenol_props(alk_name):
    def fn():
        smi, ring = B.ALKENOLS[alk_name]
        clean = Chem.MolToSmiles(Chem.MolFromSmiles(smi.replace(":1]", "]").replace(":2]", "]").replace(":3]", "]")))
        m, z, p, e = _opt_organic(clean)
        q, r = charges(z, p, 0)
        eps, occ = r.get("orbital-energies"), r.get("orbital-occupations")
        return dict(E=e, homo=float(eps[occ > 0.5].max() * 27.2114), ring=ring, smiles=clean)
    return cached(f"alk_{alk_name}", fn)


def scan_barrier(rel, cap=45.0):
    """Highest climb along a relaxed scan: max over k of E_k - min(E_0..E_k), with E_0 = 0 the start.
    The running minimum guards against the start not being the lowest structure on the path.
    Returns NaN (scan rejected) if the highest point is the last one, i.e. the scan never got over
    the top, or if the climb exceeds `cap` (a stranded geometry, not a barrier)."""
    e = np.concatenate([[0.0], np.asarray(rel, float)])
    e = e[~np.isnan(e)]
    run_min = np.minimum.accumulate(e)
    climb = e - run_min
    k = int(np.argmax(climb))
    if climb[k] > 0.5 and k == len(e) - 1:
        return float("nan")
    if climb[k] > cap:
        return float("nan")
    return float(max(0.0, climb[k]))


def diatomic_energy(z1, z2, d0, charge=0):
    def fn():
        p, e, _ = optimize(np.array([z1, z2]), np.array([[0, 0, 0], [d0, 0, 0]], float), charge)
        return {"E": e}
    return cached(f"diatomic_{z1}_{z2}_{charge}", fn)["E"]


def energetic_span(states, ts, dE_r):
    """Kozuch-Shaik energetic span on an energy profile.
    states: list of (name, E) intermediates in cycle order (first = 0 reference)
    ts:     list of (name, E, index of the intermediate it follows)
    Returns span, TDTS name, TDI name."""
    best = (-np.inf, None, None)
    for tn, Et, ti in ts:
        for k, (inn, Ei) in enumerate(states):
            dE = Et - Ei if ti >= k else Et - Ei + dE_r
            if dE > best[0]:
                best = (dE, tn, inn)
    return best


def descriptors(I0, I1, I2, I3, A, K):
    return dict(
        L_dAuN_I=I0["d_AuN"], L_dAuP_I=I0["d_AuP"], L_hemi_I=I0["hemi_I"], L_qAu_I=I0["q_Au"],
        L_vbur_I=I0["vbur"],
        I1_dAuN=I1["d_AuN"], I1_hemi=I1["hemi_III"], I1_qAu=I1["q_Au"], I1_vbur=I1["vbur"],
        I1_planarity=I1["planarity"], I1_dAuC=I1["d_AuC"],
        I2_dAuN=I2["d_AuN"], I2_slip=I2["slip"], I2_qAu=I2["q_Au"], I2_qC2=I2["q_C2"], I2_dOC=I2["d_OC2"],
        I3_dAuN=I3["d_AuN"], I3_dCC=I3["d_CC"], I3_qAu=I3["q_Au"],
        ArI_BDE=A["BDE_CI"], ArI_qipso=A["q_ipso"], ArI_lumo=A["lumo"],
        alk_homo=K["homo"], alk_ring=K["ring"])


def step_energies(lig, arx, alk, I0, I1, I2, I3, A, K):
    prod = B.ring_product(B.ARYL_IODIDES[arx], B.ALKENOLS[alk][0])
    E_prod = organic_energy(prod)
    E_Ag = cached("atom_Ag_+1", lambda: {"E": singlepoint(np.array([47]), np.zeros((1, 3)), 1)})["E"]
    E_AgI = diatomic_energy(47, 53, 2.55)
    E_B, E_BH = organic_energy(MODEL_BASE, 0), organic_energy("c1cc[nH+]cc1", 1)
    return prod, dict(dE_OA=I1["E"] - I0["E"] - A["E"],
                      dE_LX=I2["E"] + E_AgI - I1["E"] - E_Ag - K["E"],
                      dE_ATT=I3["E"] + E_BH - I2["E"] - E_B,
                      dE_RE=I0["E"] + E_prod - I3["E"])


def cheap(lig, arx, alk):
    """Intermediates only (no scans): the inputs the ML model needs, plus step energies."""
    I0, I1 = state_I0(lig), state_I1(lig, arx, scan=False)
    I2, I3 = state_I2(lig, arx, alk, scan=False), state_I3(lig, arx, alk, scan=False)
    A, K = arx_props(arx), alkenol_props(alk)
    prod, dE = step_energies(lig, arx, alk, I0, I1, I2, I3, A, K)
    return dict(ligand=lig, aryl_iodide=arx, alkenol=alk, product=prod, desc=descriptors(I0, I1, I2, I3, A, K), **dE)


def cycle(lig, arx, alk):
    """Everything for one (ligand, ArI, alkenol) cycle."""
    I0, I1 = state_I0(lig), state_I1(lig, arx)
    I2, I3 = state_I2(lig, arx, alk), state_I3(lig, arx, alk)
    A, K = arx_props(arx), alkenol_props(alk)
    prod, dE = step_energies(lig, arx, alk, I0, I1, I2, I3, A, K)
    dE_OA, dE_LX, dE_ATT, dE_RE = dE["dE_OA"], dE["dE_LX"], dE["dE_ATT"], dE["dE_RE"]
    rev_OA = scan_barrier(I1["scan_OA"])
    G_OA = max(rev_OA + dE_OA, 0.0) if not np.isnan(rev_OA) else float("nan")   # forward, from I0 + ArI
    G_ATT, G_RE = scan_barrier(I2["scan_ATT"]), scan_barrier(I3["scan_RE"])
    # profile, relative to I0 + ArI + alkenol + B
    s0 = 0.0; s1 = dE_OA; s2 = s1 + dE_LX; s3 = s2 + dE_ATT; s4 = s3 + dE_RE
    states = [("I0", s0), ("I1", s1), ("I2", s2), ("I3", s3)]
    ts = [("TS_OA", s0 + G_OA, 0), ("TS_ATT", s2 + G_ATT, 2), ("TS_RE", s3 + G_RE, 3)]
    if np.isnan([G_OA, G_ATT, G_RE]).any():
        span, tdts, tdi = float("nan"), None, None
    else:
        span, tdts, tdi = energetic_span(states, ts, s4)
    return dict(ligand=lig, aryl_iodide=arx, alkenol=alk, product=prod,
                dE_OA=dE_OA, dE_LX=dE_LX, dE_ATT=dE_ATT, dE_RE=dE_RE, dE_rxn=s4,
                dG_OA=G_OA, dG_ATT=G_ATT, dG_RE=G_RE, rev_OA=rev_OA,
                span=span, TDTS=tdts, TDI=tdi,
                profile=dict(states=states, ts=[(n, e) for n, e, _ in ts], end=s4),
                desc=descriptors(I0, I1, I2, I3, A, K),
                scans=dict(OA=I1["scan_OA"], ATT=I2["scan_ATT"], RE=I3["scan_RE"]))
