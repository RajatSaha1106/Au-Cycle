"""
Evaluate the step-feasibility model on the xTB dataset.

  * leave-one-cycle-out (LOO): the model has seen the ligand, the aryl iodide and the alkenol
    in other combinations
  * leave-one-ligand-out (LOLO): the realistic case, a ligand the model has never seen
For each: mean-of-training baseline, ridge on descriptors, StepNet on descriptors,
StepNet on graph + descriptors.  Reports MAE per step and whether the turnover-determining
TS (energetic span) is identified correctly.  Writes results/eval.json.
"""
import json, sys, time
import numpy as np
from aucycle import model as M

rows = M.load()
X, Y, keys = M.arrays(rows)
n = len(rows)
ligs = sorted({r["ligand"] for r in rows})
true_tdts = [M.tdts_from(y)[1] if np.isfinite(y).all() else None for y in Y]
EPOCHS = int(sys.argv[1]) if len(sys.argv) > 1 else 500


def folds(kind):
    if kind == "LOO":
        return [([j for j in range(n) if j != i], [i]) for i in range(n)]
    return [([j for j in range(n) if rows[j]["ligand"] != L], [j for j in range(n) if rows[j]["ligand"] == L]) for L in ligs]


def run(kind, method):
    P = np.zeros_like(Y)
    for tr, te in folds(kind):
        if method == "mean":
            P[te] = np.nanmean(Y[tr], 0)
        elif method == "ridge":
            P[te] = M.ridge_predict(rows, tr, te)
        else:
            preds = [M.train(rows, tr, use_graph=(method == "gnn"), epochs=EPOCHS, seed=s)(te) for s in range(3)]
            P[te] = np.mean(preds, 0)          # 3-seed ensemble
    mae = {t: float(np.nanmean(np.abs(P[:, j] - Y[:, j]))) for j, t in enumerate(M.TARGETS)}
    acc = float(np.mean([M.tdts_from(p)[1] == t for p, t in zip(P, true_tdts) if t is not None]))
    return dict(mae=mae, tdts_acc=acc, pred=P.tolist())


if __name__ == "__main__":
    out = dict(n=n, ligands=ligs, targets=M.TARGETS, y=Y.tolist(), true_tdts=true_tdts,
               rows=[(r["ligand"], r["aryl_iodide"], r["alkenol"]) for r in rows], spread={t: float(np.nanstd(Y[:, j])) for j, t in enumerate(M.TARGETS)},
               n_valid={t: int(np.isfinite(Y[:, j]).sum()) for j, t in enumerate(M.TARGETS)})
    for kind in ["LOO", "LOLO"]:
        for method in ["mean", "ridge", "desc", "gnn"]:
            t = time.time()
            res = run(kind, method)
            out[f"{kind}_{method}"] = res
            print(f"{kind:5s} {method:6s} " + " ".join(f"{k}:{v:5.2f}" for k, v in res["mae"].items())
                  + f"  TDTS acc {res['tdts_acc']:.2f}  ({time.time()-t:.0f}s)", flush=True)
    json.dump(out, open("results/eval.json", "w"))
