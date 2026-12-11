"""
Diagnose a catalytic cycle without any transition-state scan.

  python diagnose.py "iPr2P/NMe2" "4-CF3-C6H4I" "hex-5-en-1-ol (6-exo)"

1. optimises the four intermediates with GFN2-xTB (minutes, not the hour the scans take)
2. trains the step model on every cycle in results/ (3-seed ensemble, graph + descriptors)
3. prints the predicted barrier of each elementary step, the energetic span, and a verdict.

New ligands / aryl iodides / alkenols: add them to the dictionaries in aucycle/build.py
(mapped SMILES; see the comments there) and call with their names.
"""
import sys
import numpy as np
from aucycle import model as M
from aucycle import cycle as C

if __name__ == "__main__":
    lig, arx, alk = sys.argv[1:4]
    rows = M.load()
    new = C.cheap(lig, arx, alk)
    for t in M.BARRIERS:
        new[t] = np.nan                      # unknown: that is what we predict
    allrows = rows + [new]
    X, _, _ = M.arrays(rows)
    tr, te = list(range(len(rows))), [len(rows)]
    preds = np.mean([M.train(allrows, tr, use_graph=True, seed=s)(te)[0] for s in range(3)], 0)
    # step energies come straight from xTB for the new cycle; barriers from the model
    p = np.array(list(preds[:3]) + [new[t] for t in M.ENERGIES])
    print(f"\n{lig} | {arx} | {alk}")
    fwd = [max(p[0] + p[3], 0.0), p[1], p[2]]
    for name, v in zip(["oxidative addition", "alkene attack (oxyauration)", "reductive elimination"], fwd):
        print(f"  predicted barrier, {name:30s} {v:6.1f} kcal/mol  (GFN2-xTB level)")
    print("  verdict:", M.diagnose(p))
