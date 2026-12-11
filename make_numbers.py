"""Write report/numbers.tex and report/table_rows.tex from results (every number in the paper comes from here)."""
import json, re
import numpy as np
from aucycle import model as M

rows = M.load()
ev = json.load(open("results/eval.json"))
tst = json.load(open("results/tests.json"))
R = "paper/"
Y = np.array([[r[t] for t in M.TARGETS] for r in rows])
ligs = sorted({r["ligand"] for r in rows})
others = [l for l in ligs if not l.startswith("MeDalphos")]


def f1(x): return f"{x:.1f}"


nums = {
    "nCycles": len(rows), "nLigands": len(ligs), "nArI": len({r["aryl_iodide"] for r in rows}),
    "nAlk": len({r["alkenol"] for r in rows}),
    "nScans": len({(r["ligand"], r["aryl_iodide"]) for r in rows}) + 2 * len(rows),
    "nDesc": len(rows[0]["desc"]),
    "secPerCycle": f"{np.mean([r['seconds'] for r in rows]):.0f}",
    "maeLOOOA": f1(ev["LOO_gnn"]["mae"]["rev_OA"]), "maeLOOATT": f1(ev["LOO_gnn"]["mae"]["dG_ATT"]),
    "maeLOORE": f1(ev["LOO_gnn"]["mae"]["dG_RE"]),
    "meanOA": f1(np.nanmean([r["dG_OA"] for r in rows])), "meanATT": f1(np.nanmean(Y[:, 1])), "meanRE": f1(np.nanmean(Y[:, 2])),
    "nRejected": int(sum(np.isnan(r["rev_OA"]) for r in {(r["ligand"], r["aryl_iodide"]): r for r in rows}.values())
                     + sum(np.isnan(r["dG_ATT"]) + np.isnan(r["dG_RE"]) for r in rows)),
    "nSpan": int(sum(r["TDTS"] is not None for r in rows)),
    "fracATT": f"{sum(r['TDTS'] == 'TS_ATT' for r in rows)}",
    "planarity": f"{np.mean([r['desc']['I1_planarity'] for r in rows]):.0f}",
    "dANIzero": f"{np.mean([r['desc']['L_dAuN_I'] for r in rows]):.2f}",
    "dANIone": f"{np.mean([r['desc']['I1_dAuN'] for r in rows]):.2f}",
    "dANItwo": f"{np.mean([r['desc']['I2_dAuN'] for r in rows]):.2f}",
    "dANIthree": f"{np.mean([r['desc']['I3_dAuN'] for r in rows]):.2f}",
    "ligandlist": ", ".join(o.replace("tBu", "$t$Bu").replace("iPr", "$i$Pr").replace("2P", "$_2$P").replace("NMe2", "NMe$_2$") for o in others),
    "deltaLow": f"{tst['err_low']:.2f}", "deltaHigh": f"{tst['err_delta']:.2f}",
}
hemi = np.array([r["desc"]["I1_hemi"] for r in rows]); rev = np.array([r["rev_OA"] for r in rows]); deo = np.array([r["dE_OA"] for r in rows])
att = np.array([r["dG_ATT"] for r in rows]); re_ = np.array([r["dG_RE"] for r in rows])
cats = [sorted({r[c] for r in rows}) for c in ["ligand", "aryl_iodide", "alkenol"]]
Xoh = np.array([np.concatenate([[1.0]] + [[float(r[c] == v) for v in vs] for c, vs in zip(["ligand", "aryl_iodide", "alkenol"], cats)]) for r in rows])
def add_loo(y):
    P = []
    for i in range(len(y)):
        tr = [j for j in range(len(y)) if j != i]; A = Xoh[tr]
        w = np.linalg.solve(A.T @ A + 0.5 * np.eye(A.shape[1]), A.T @ y[tr]); P.append(Xoh[i] @ w)
    return np.abs(np.array(P) - y).mean()
per_lig = {L: (np.mean([r["desc"]["I1_hemi"] for r in rows if r["ligand"] == L]), np.mean([r["rev_OA"] for r in rows if r["ligand"] == L])) for L in ligs}
nums.update({
    "nOAzero": int(sum(r["dG_OA"] < 0.01 for r in rows)),
    "rHemiRev": f"{np.corrcoef(hemi, rev)[0, 1]:.2f}", "rHemiDEOA": f"{np.corrcoef(hemi, deo)[0, 1]:.2f}",
    "nTDTSATT": int(sum(r["TDTS"] == "TS_ATT" for r in rows)), "nTDTSRE": int(sum(r["TDTS"] == "TS_RE" for r in rows)),
    "nTDTSOA": int(sum(r["TDTS"] == "TS_OA" for r in rows)),
    "attMin": f1(att.min()), "attMax": f1(att.max()), "reMin": f1(re_.min()), "reMax": f1(re_.max()),
    "revMin": f1(rev.min()), "revMax": f1(rev.max()),
    "sdATT": f1(att.std()), "sdRE": f1(re_.std()), "sdREV": f1(rev.std()),
    "addATT": f1(add_loo(att)), "addRE": f1(add_loo(re_)),
    "mATT": f1(ev["LOO_mean"]["mae"]["dG_ATT"]), "mRE": f1(ev["LOO_mean"]["mae"]["dG_RE"]),
    "mREV": f1(ev["LOO_mean"]["mae"]["rev_OA"]), "mDEOA": f1(ev["LOO_mean"]["mae"]["dE_OA"]),
    "rREV": f1(ev["LOO_ridge"]["mae"]["rev_OA"]), "rDEOA": f1(ev["LOO_ridge"]["mae"]["dE_OA"]),
    "gDEOA": f1(ev["LOO_gnn"]["mae"]["dE_OA"]),
    "accMeanLOO": f"{ev['LOO_mean']['tdts_acc']:.2f}", "accGnnLOO": f"{ev['LOO_gnn']['tdts_acc']:.2f}",
    "accGnnLOLO": f"{ev['LOLO_gnn']['tdts_acc']:.2f}", "accDescLOLO": f"{ev['LOLO_desc']['tdts_acc']:.2f}",
    "hemiAd": f1(per_lig["MeDalphos (Ad2P/NMe2)"][0]), "hemiiPr": f1(per_lig["iPr2P/NMe2"][0]),
    "hemitBu": f1(per_lig["tBu2P/NMe2"][0]), "hemiPyr": f1(per_lig["iPr2P/N-pyrrolidinyl"][0]),
    "revAd": f1(per_lig["MeDalphos (Ad2P/NMe2)"][1]), "reviPr": f1(per_lig["iPr2P/NMe2"][1]),
    "revtBu": f1(per_lig["tBu2P/NMe2"][1]), "revPyr": f1(per_lig["iPr2P/N-pyrrolidinyl"][1]),
})
pw = json.load(open("results/pathways.json"))
nm = {"TS_OA": "oxidative addition", "TS_ATT": "alkene attack", "TS_RE": "reductive elimination", None: "--"}
for t, o in pw.items():
    for j, s_ in enumerate(["OA", "ATT", "RE"]):
        nums[f"p{t}{s_}"] = f1(o["predicted"][j])
        if o["computed"] is not None:
            nums[f"c{t}{s_}"] = f1(o["computed"][j])
    nums[f"p{t}TDTS"] = nm[o["tdts_predicted"]]; nums[f"c{t}TDTS"] = nm[o["tdts_computed"]]
with open(R + "numbers.tex", "w") as f:
    for k, v in nums.items():
        f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")

names = {"mean": "Guess the mean", "ridge": "Ridge (descriptors)", "desc": "StepNet (descriptors)", "gnn": "StepNet (graph + desc.)"}
lines = []
for kind in ["LOO", "LOLO"]:
    for i, m in enumerate(["mean", "ridge", "desc", "gnn"]):
        e = ev[f"{kind}_{m}"]
        lines.append(f"{kind if i == 0 else ''} & {names[m]} & {f1(e['mae']['rev_OA'])} & {f1(e['mae']['dE_OA'])} & {f1(e['mae']['dG_ATT'])} & {f1(e['mae']['dG_RE'])} & {e['tdts_acc']:.2f} \\\\")
    if kind == "LOO":
        lines.append("\\midrule")
open(R + "table_rows.tex", "w").write("\n".join(lines) + "\n")
print(json.dumps(nums, indent=1))
print("\n".join(lines))
