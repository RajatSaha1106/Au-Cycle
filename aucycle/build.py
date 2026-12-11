"""
Assemble 3D starting structures for the intermediates of ligand-enabled
Au(I)/Au(III) 1,2-oxyarylation of alkenols (mechanism as established for (MeDalphos)Au catalysis):

  I0   [(P,N)Au]+                       Au(I), P,N-chelate
  I1   [(P,N)Au(Ar)(I)]+                Au(III) after oxidative addition of Ar-I
  I2   [(P,N)Au(Ar)(eta2-alkenol)]2+    Au(III) after iodide abstraction (Ag+) and alkene binding
  I3   [(P,N)Au(Ar)(CH2-ring)]+         Au(III) alkyl after anti-oxyauration and deprotonation
  P    Ar-CH2-ring  + I0                after C(sp2)-C(sp3) reductive elimination

Molecules are written as mapped SMILES fragments, joined to an Au atom as an RDKit
graph, embedded with ETKDG and then relaxed with GFN2-xTB (see xtb.py).
An eta2-alkene is entered as a metallacyclopropane so the hydrogen count is right;
the xTB relaxation turns it into a pi-complex.
"""
from __future__ import annotations
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

AD = "C23CC4CC(CC(C4)C2)C3"

# (P,N) ligands of the MeDalphos family: R2P-(o-C6H4)-NR'2.  Map 1 = N donor, map 2 = P donor.
LIGANDS = {
    "MeDalphos (Ad2P/NMe2)": f"C[N:1](C)c1ccccc1[P:2]({AD}){AD}",
    "tBu2P/NMe2":            "C[N:1](C)c1ccccc1[P:2](C(C)(C)C)C(C)(C)C",
    "iPr2P/NMe2":            "C[N:1](C)c1ccccc1[P:2](C(C)C)C(C)C",
    "iPr2P/N-pyrrolidinyl":  "C1CC[N:1](C1)c1ccccc1[P:2](C(C)C)C(C)C",
}

# Aryl iodides: map 1 = ipso carbon, map 2 = iodine
ARYL_IODIDES = {
    "PhI":         "[c:1]1([I:2])ccccc1",
    "4-MeO-C6H4I": "COc1cc[c:1]([I:2])cc1",
    "4-CF3-C6H4I": "FC(F)(F)c1cc[c:1]([I:2])cc1",
    "2-Me-C6H4I":  "Cc1cccc[c:1]1[I:2]",
    "4-F-C6H4I":   "Fc1cc[c:1]([I:2])cc1",      # not in the training set: used to demonstrate diagnose.py
}

# Alkenols: map 1 = terminal CH2, map 2 = internal CH, map 3 = O.  Ring size of the exo-cyclisation.
ALKENOLS = {
    "2,2-Me2-pent-4-en-1-ol (5-exo)": ("[CH2:1]=[CH:2]CC(C)(C)C[OH:3]", 5),
    "hex-5-en-1-ol (6-exo)":          ("[CH2:1]=[CH:2]CCCC[OH:3]", 6),
}


def _mapidx(m, num):
    for a in m.GetAtoms():
        if a.GetAtomMapNum() == num:
            return a.GetIdx()
    raise KeyError(num)


def _clear_maps(m):
    for a in m.GetAtoms():
        a.SetAtomMapNum(0)


def aryl_fragment(arx_smiles):
    """Ar group with the iodide removed; returns (mol, ipso_idx)."""
    m = Chem.RWMol(Chem.MolFromSmiles(arx_smiles))
    m.RemoveAtom(_mapidx(m, 2))
    m = m.GetMol(); Chem.SanitizeMol(m)
    ipso = _mapidx(m, 1)
    m.GetAtomWithIdx(ipso).SetNoImplicit(True)
    return m, ipso


def ring_product(arx_smiles, alkenol_smiles):
    """Ar-CH2-(oxacycle): the oxyarylation product as SMILES (no maps)."""
    ar = Chem.MolFromSmiles(arx_smiles); al = Chem.MolFromSmiles(alkenol_smiles)
    rw = Chem.RWMol(Chem.CombineMols(al, ar))
    n = al.GetNumAtoms()
    c1, c2, o = _mapidx(al, 1), _mapidx(al, 2), _mapidx(al, 3)
    ipso, iod = _mapidx(ar, 1) + n, _mapidx(ar, 2) + n
    rw.GetBondBetweenAtoms(c1, c2).SetBondType(Chem.BondType.SINGLE)
    rw.AddBond(c2, o, Chem.BondType.SINGLE)
    rw.AddBond(c1, ipso, Chem.BondType.SINGLE)
    rw.RemoveAtom(iod)
    for a in rw.GetAtoms():
        a.SetNoImplicit(False); a.SetNumExplicitHs(0)
    m = rw.GetMol(); _clear_maps(m); Chem.SanitizeMol(m)
    return Chem.MolToSmiles(m)


def alkyl_fragment(alkenol_smiles):
    """The cyclised CH2-(oxacycle) fragment bound through the former terminal CH2."""
    al = Chem.MolFromSmiles(alkenol_smiles)
    rw = Chem.RWMol(al)
    c1, c2, o = _mapidx(al, 1), _mapidx(al, 2), _mapidx(al, 3)
    rw.GetBondBetweenAtoms(c1, c2).SetBondType(Chem.BondType.SINGLE)
    rw.AddBond(c2, o, Chem.BondType.SINGLE)
    for a in rw.GetAtoms():
        a.SetNoImplicit(False); a.SetNumExplicitHs(0)
    rw.GetAtomWithIdx(c1).SetNoImplicit(True); rw.GetAtomWithIdx(c1).SetNumExplicitHs(2)
    rw.GetAtomWithIdx(o).SetNoImplicit(True); rw.GetAtomWithIdx(o).SetNumExplicitHs(0)
    m = rw.GetMol(); Chem.SanitizeMol(m)
    return m, c1


# Square-planar template, Au at the origin.  P and N cis; the aryl goes trans to N and the
# fourth ligand trans to P.  That is the isomer DFT finds far more stable (aryl trans to the
# weaker trans-influence N donor; Chem. Eur. J. 2022, PMC9805180), so it is imposed here.
SITE = {"P": (2.30, 0.0, 0.0), "N": (0.0, 2.25, 0.0), "trans_N": (0.0, -2.05, 0.0), "trans_P": (-2.15, 0.0, 0.0)}


def assemble(ligand_smiles, parts, seed=11):
    """parts: list of (mol, [donor indices]) bonded to Au; part 0 goes trans to N, part 1 trans to P.
    An eta2 part (two donors) is placed perpendicular to the coordination plane.
    Returns (Hs mol, index dict, offsets)."""
    lig = Chem.MolFromSmiles(ligand_smiles)
    nN, nP = _mapidx(lig, 1), _mapidx(lig, 2)
    rw = Chem.RWMol(lig)
    au = rw.AddAtom(Chem.Atom(79))
    rw.AddBond(au, nN, Chem.BondType.SINGLE); rw.AddBond(au, nP, Chem.BondType.SINGLE)
    rw.GetAtomWithIdx(nN).SetFormalCharge(1); rw.GetAtomWithIdx(nP).SetFormalCharge(1)
    offsets, idx = [], {"Au": au, "N": nN, "P": nP}
    for mol, donors in parts:
        off = rw.GetNumAtoms(); offsets.append(off)
        for a in mol.GetAtoms():
            na = Chem.Atom(a.GetAtomicNum()); na.SetFormalCharge(a.GetFormalCharge())
            na.SetIsAromatic(a.GetIsAromatic()); na.SetNoImplicit(True)
            na.SetNumExplicitHs(a.GetTotalNumHs()); na.SetAtomMapNum(a.GetAtomMapNum())
            rw.AddAtom(na)
        for b in mol.GetBonds():
            rw.AddBond(b.GetBeginAtomIdx() + off, b.GetEndAtomIdx() + off, b.GetBondType())
        for d in donors:
            rw.AddBond(au, d + off, Chem.BondType.SINGLE)
    m = rw.GetMol()
    m.UpdatePropertyCache(strict=False)
    Chem.SanitizeMol(m, Chem.SanitizeFlags.SANITIZE_ALL ^ Chem.SanitizeFlags.SANITIZE_PROPERTIES)
    mh = Chem.AddHs(m)
    from rdkit.Geometry import Point3D
    cmap = {au: Point3D(0, 0, 0), nP: Point3D(*SITE["P"]), nN: Point3D(*SITE["N"])}
    for k, (mol, donors) in enumerate(parts):
        site = SITE["trans_N" if k == 0 else "trans_P"]
        if len(donors) == 1:
            cmap[donors[0] + offsets[k]] = Point3D(*site)
        else:                                   # eta2: C=C perpendicular to the plane, centred on the site
            r = np.array(site) * 1.08
            cmap[donors[0] + offsets[k]] = Point3D(r[0], r[1], 0.69)
            cmap[donors[1] + offsets[k]] = Point3D(r[0], r[1], -0.69)
    for s in range(seed, seed + 30):
        ps = AllChem.ETKDGv3(); ps.randomSeed = s; ps.useRandomCoords = True; ps.maxIterations = 2000
        ps.SetCoordMap(cmap)
        if AllChem.EmbedMolecule(mh, ps) == 0:
            break
    else:
        raise RuntimeError("embedding failed")
    # ETKDG honours the map only up to a rigid motion; align the template exactly
    conf = mh.GetConformer()
    keys = list(cmap)
    A = np.array([list(conf.GetAtomPosition(i)) for i in keys]); Bm = np.array([[cmap[i].x, cmap[i].y, cmap[i].z] for i in keys])
    ca, cb = A.mean(0), Bm.mean(0)
    U, S, Vt = np.linalg.svd((A - ca).T @ (Bm - cb)); dmat = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    R = U @ dmat @ Vt
    X = (conf.GetPositions() - ca) @ R + cb
    for i in range(mh.GetNumAtoms()):
        conf.SetAtomPosition(i, Point3D(*X[i]))
    return mh, idx, offsets


def numbers_positions(mh):
    return (np.array([a.GetAtomicNum() for a in mh.GetAtoms()]),
            mh.GetConformer().GetPositions())


def organic(smiles, seed=11):
    m = Chem.AddHs(Chem.MolFromSmiles(smiles))
    ps = AllChem.ETKDGv3(); ps.randomSeed = seed
    AllChem.EmbedMolecule(m, ps); AllChem.MMFFOptimizeMolecule(m)
    return m
