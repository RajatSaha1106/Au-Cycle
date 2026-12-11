"""Predicted pathways for representative cycles: per-step barriers (xTB scan vs model) and the
turnover-determining step.  In-set cycles use leave-one-cycle-out predictions (results/eval.json);
the 4-fluoro cycle is outside the data set and is predicted by a model trained on all 32 cycles."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from aucycle import model as M
from aucycle import cycle as C

BLUE, GRAY, INK, INK2 = "#257de0", "#b8b8b8", "#191919", "#666666"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"], "font.size": 7,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
                     "axes.edgecolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "savefig.bbox": "tight"})

CASES = [  # (ligand, ArI, alkenol, tag)
    ("MeDalphos (Ad2P/NMe2)", "PhI", "2,2-Me2-pent-4-en-1-ol (5-exo)", "a"),
    ("MeDalphos (Ad2P/NMe2)", "4-CF3-C6H4I", "hex-5-en-1-ol (6-exo)", "b"),
    ("iPr2P/N-pyrrolidinyl", "4-MeO-C6H4I", "hex-5-en-1-ol (6-exo)", "c"),
    ("iPr2P/NMe2", "4-F-C6H4I", "2,2-Me2-pent-4-en-1-ol (5-exo)", "d"),
]
NAMES = {"TS_OA": "OA", "TS_ATT": "ATT", "TS_RE": "RE"}


def forward(p):
    return [max(p[0] + p[3], 0.0), p[1], p[2]]


def main():
    ev = json.load(open("results/eval.json"))
    rows = M.load()
    keys = [tuple(r) for r in ev["rows"]]
    P = np.array(ev["LOO_gnn"]["pred"]); Y = np.array(ev["y"])
    out = {}
    for lig, arx, alk, tag in CASES:
        k = (lig, arx, alk)
        if k in keys:
            i = keys.index(k)
            comp, pred = forward(Y[i]), forward(P[i])
            tdts_c, tdts_p = M.tdts_from(Y[i])[1], M.tdts_from(P[i])[1]
        else:   # outside the data set
            new = C.cheap(lig, arx, alk)
            for t in M.BARRIERS:
                new[t] = np.nan
            allrows = rows + [new]
            tr, te = list(range(len(rows))), [len(rows)]
            pb = np.mean([M.train(allrows, tr, use_graph=True, seed=s)(te)[0] for s in range(3)], 0)
            p = np.array(list(pb[:3]) + [new[t] for t in M.ENERGIES])
            comp, pred, tdts_c, tdts_p = None, forward(p), None, M.tdts_from(p)[1]
        out[tag] = dict(case=k, computed=comp, predicted=pred, tdts_computed=tdts_c, tdts_predicted=tdts_p,
                        verdict=M.diagnose(np.array(P[keys.index(k)]) if k in keys else p))
        fig, ax = plt.subplots(figsize=(1.95, 1.25))
        x = np.arange(3); w = 0.36
        if comp is not None:
            ax.bar(x - w / 2, comp, w, color=GRAY, label="xTB scan")
            ax.bar(x + w / 2, pred, w, color=BLUE, label="model")
        else:
            ax.bar(x, pred, w, color=BLUE, label="model")
        for xi, v in zip(x + (w / 2 if comp is not None else 0), pred):
            ax.text(xi, v + 0.15, f"{v:.1f}", ha="center", va="bottom", fontsize=5.5, color=INK)
        if comp is not None:
            for xi, v in zip(x - w / 2, comp):
                ax.text(xi, v + 0.15, f"{v:.1f}", ha="center", va="bottom", fontsize=5.5, color=INK2)
        lim = ["TS_OA", "TS_ATT", "TS_RE"].index(tdts_p)
        top = max(pred + (comp or [0]))
        ax.annotate("TDTS", (x[lim] + (w / 2 if comp is not None else 0), pred[lim]),
                    xytext=(0, 9), textcoords="offset points", ha="center", fontsize=6, color=BLUE,
                    fontweight="bold")
        ax.set_xticks(x, ["OA", "ATT", "RE"])
        ax.set_ylim(0, max(top * 1.5, 4))
        ax.set_ylabel("barrier (kcal/mol)", fontsize=6.5)
        if tag == "a":
            ax.legend(frameon=False, fontsize=6, loc="upper left", handlelength=1)
        fig.savefig(f"paper/path_{tag}.pdf"); plt.close(fig)
    json.dump(out, open("results/pathways.json", "w"), indent=1, default=float)
    for t, o in out.items():
        print(t, o["case"], "comp", np.round(o["computed"], 1) if o["computed"] else None,
              "pred", np.round(o["predicted"], 1), o["tdts_computed"], o["tdts_predicted"])


if __name__ == "__main__":
    main()
