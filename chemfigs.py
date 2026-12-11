"""Vector structure drawings (RDKit -> SVG -> PDF) for the paper's schemes."""
import os
import cairosvg
from rdkit import Chem
from rdkit.Chem import AllChem, rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D
from aucycle import build as B
from aucycle.cycle import _alkenol_eta2

OUT = "paper/struct"
os.makedirs(OUT, exist_ok=True)
rdDepictor.SetPreferCoordGen(True)


def clean_smiles(mapped):
    m = Chem.MolFromSmiles(mapped)
    for a in m.GetAtoms():
        a.SetAtomMapNum(0)
    return Chem.MolToSmiles(m)


def draw(mol, name, w=260, h=200, legend="", scale_font=1.0):
    cm = getattr(mol, "_cmap", None)
    mol = Chem.Mol(mol)
    if cm:
        from rdkit.Geometry import Point2D
        rdDepictor.SetPreferCoordGen(False)
        rdDepictor.Compute2DCoords(mol, coordMap={i: Point2D(*xy) for i, xy in cm.items()})
        rdDepictor.SetPreferCoordGen(True)
    else:
        rdDepictor.Compute2DCoords(mol)
    d = rdMolDraw2D.MolDraw2DSVG(w, h)
    o = d.drawOptions()
    o.bondLineWidth = 1.6
    o.fixedBondLength = 22
    o.baseFontSize = 0.62 * scale_font
    o.additionalAtomLabelPadding = 0.08
    o.useBWAtomPalette()
    o.clearBackground = False
    o.padding = 0.04
    o.legendFontSize = 14
    rdMolDraw2D.PrepareAndDrawMolecule(d, mol, legend=legend, kekulize=True)
    d.FinishDrawing()
    svg = d.GetDrawingText()
    cairosvg.svg2pdf(bytestring=svg.encode(), write_to=f"{OUT}/{name}.pdf")


def organic(smiles, name, **kw):
    draw(Chem.MolFromSmiles(smiles), name, **kw)


DRAW_LIG = {"MeDalphos (Ad2P/NMe2)": "C[N:1](C)c1ccccc1[P:2]([*])[*]"}   # Ad drawn as a label


def complex_mol(lig, parts, charge_label=None):
    """2D drawing graph: P->Au and N->Au as dative bonds; Au bonded to the other ligands."""
    L = Chem.MolFromSmiles(DRAW_LIG.get(lig, B.LIGANDS[lig]))
    nN, nP = B._mapidx(L, 1), B._mapidx(L, 2)
    rw = Chem.RWMol(L)
    au = rw.AddAtom(Chem.Atom(79))
    rw.AddBond(nN, au, Chem.BondType.DATIVE); rw.AddBond(nP, au, Chem.BondType.DATIVE)
    r = 1.5
    cm = {au: (0.0, 0.0), nP: (-r, r * 0.0 + 1.06), nN: (-r * 0.7, -1.06)}
    cm = {au: (0.0, 0.0), nP: (-1.06, 1.06), nN: (-1.06, -1.06)}
    sites = [(1.06, 1.06), (1.06, -1.06)]        # trans to N, trans to P
    for k, (mol, donors, btype) in enumerate(parts):
        off = rw.GetNumAtoms()
        if len(donors) == 1:
            cm[donors[0] + off] = sites[k]
        else:
            cm[donors[0] + off] = (1.45, -0.55); cm[donors[1] + off] = (0.75, -1.45)
        for a in mol.GetAtoms():
            na = Chem.Atom(a.GetAtomicNum()); na.SetIsAromatic(a.GetIsAromatic())
            na.SetFormalCharge(a.GetFormalCharge()); na.SetNoImplicit(True); na.SetNumExplicitHs(a.GetTotalNumHs())
            rw.AddAtom(na)
        for b in mol.GetBonds():
            rw.AddBond(b.GetBeginAtomIdx() + off, b.GetEndAtomIdx() + off, b.GetBondType())
        for d in donors:
            if btype == "dative":
                rw.AddBond(d + off, au, Chem.BondType.DATIVE)
            else:
                rw.AddBond(au, d + off, Chem.BondType.SINGLE)
    m = rw.GetMol()
    for a in m.GetAtoms():
        a.SetAtomMapNum(0)
    m.UpdatePropertyCache(strict=False)
    Chem.SanitizeMol(m, Chem.SanitizeFlags.SANITIZE_ALL ^ Chem.SanitizeFlags.SANITIZE_PROPERTIES)
    if charge_label:
        m.GetAtomWithIdx(au).SetProp("atomLabel", charge_label)
    for a in m.GetAtoms():
        if a.GetAtomicNum() == 0:
            a.SetProp("atomLabel", "Ad")
    m._cmap = cm
    return m


if __name__ == "__main__":
    # substrates and products
    for k, v in B.ARYL_IODIDES.items():
        organic(clean_smiles(v), "ArI_" + k.replace("/", "_"), w=150, h=120)
    for k, (v, ring) in B.ALKENOLS.items():
        organic(clean_smiles(v), "alk_" + str(ring), w=190, h=120)
        for a, av in B.ARYL_IODIDES.items():
            organic(B.ring_product(av, v), f"prod_{a}_{ring}", w=210, h=140)
    # ligands
    for i, (k, v) in enumerate(B.LIGANDS.items(), 1):
        organic(clean_smiles(v), f"lig_{i}", w=230, h=200)
    # intermediates for MeDalphos / PhI / 2,2-dimethylpent-4-en-1-ol
    lig = "MeDalphos (Ad2P/NMe2)"
    ar, ipso = B.aryl_fragment(B.ARYL_IODIDES["PhI"])
    al = B.ALKENOLS["2,2-Me2-pent-4-en-1-ol (5-exo)"][0]
    alm = Chem.MolFromSmiles(al)
    c1, c2 = B._mapidx(alm, 1), B._mapidx(alm, 2)
    alk, cc = B.alkyl_fragment(al)
    draw(complex_mol(lig, [], "Au<sup>+</sup>"), "I0", w=200, h=170)
    draw(complex_mol(lig, [(ar, [ipso], "single"), (Chem.MolFromSmiles("[I]"), [0], "single")], "Au<sup>+</sup>"), "I1", w=260, h=230)
    draw(complex_mol(lig, [(ar, [ipso], "single"), (alm, [c1, c2], "dative")], "Au<sup>2+</sup>"), "I2", w=300, h=240)
    draw(complex_mol(lig, [(ar, [ipso], "single"), (alk, [cc], "single")], "Au<sup>+</sup>"), "I3", w=300, h=240)
    print("structures written to", OUT)
