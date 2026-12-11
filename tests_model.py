"""Code checks (not results): graph building, a forward pass, and that the Delta-learning path
recovers a known additive correction on synthetic numbers."""
import numpy as np, torch
torch.set_num_threads(1)   # reproducible numbers
from aucycle import build as B
from aucycle import model as M

g = M.cycle_graph("iPr2P/NMe2", "PhI", "2,2-Me2-pent-4-en-1-ol (5-exo)")
print("graph nodes/edges:", g[0].shape, g[1].shape, "roles:", torch.bincount(g[2]).tolist())
assert torch.bincount(g[2])[1] == 1                      # exactly one gold

# synthetic rows: 24 fake cycles; high = low + 5*desc0 - 3  (a pure code test)
rng = np.random.default_rng(0)
combos = [(l, a, k) for l in B.LIGANDS for a in B.ARYL_IODIDES for k in B.ALKENOLS][:24]
rows = []
for l, a, k in combos:
    d = {f"d{i}": float(rng.normal()) for i in range(5)}
    r = dict(ligand=l, aryl_iodide=a, alkenol=k, desc=d)
    for t in M.TARGETS: r[t] = float(rng.normal() * 2)
    rows.append(r)
X, Y, _ = M.arrays(rows)
low = Y.copy()
for r, x in zip(rows, X):
    for j, t in enumerate(M.TARGETS): r[t] = r[t] + 5 * x[0] - 3
X, Y, _ = M.arrays(rows)
tr, te = list(range(18)), list(range(18, 24))
pred = M.train(rows, tr, use_graph=True, epochs=300, low=low)(te)
err_delta = np.abs(pred - Y[te]).mean(); err_low = np.abs(low[te] - Y[te]).mean()
print(f"delta-learning test: MAE low-level {err_low:.2f} -> corrected {err_delta:.2f}")
assert err_delta < 0.5 * err_low
import json, os; os.makedirs("results", exist_ok=True); json.dump({"err_low": float(err_low), "err_delta": float(err_delta)}, open("results/tests.json", "w"))
print("diagnose():", M.diagnose([13.0, 8.0, 18.0, -10.0, -5.0, -20.0, -30.0]))
print("all checks passed")
