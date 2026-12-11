"""Figures for the report, from results/cycles_*.jsonl and results/eval.json."""
import json, glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from aucycle import model as M

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"], "font.size": 8,
                     "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
                     "figure.dpi": 200, "savefig.bbox": "tight"})
COL = 3.4   # one PRX column, inches

rows = M.load()
STEP = {"OA": "oxidative addition", "ATT": "alkene attack", "RE": "reductive elimination"}


def profile_figure(lig="MeDalphos (Ad2P/NMe2)", arx="PhI", alk="2,2-Me2-pent-4-en-1-ol (5-exo)", fn="fig_profile.pdf"):
    cand = [r for r in rows if r["ligand"] == lig and r["TDTS"] is not None]
    r = next((r for r in cand if (r["aryl_iodide"], r["alkenol"]) == (arx, alk)), cand[0])
    st = dict(r["profile"]["states"]); ts = dict(r["profile"]["ts"])
    seq = [("I0", st["I0"]), ("TS_OA", ts["TS_OA"]), ("I1", st["I1"]), ("I2", st["I2"]), ("TS_ATT", ts["TS_ATT"]),
           ("I3", st["I3"]), ("TS_RE", ts["TS_RE"]), ("P + I0", r["profile"]["end"])]
    fig, ax = plt.subplots(figsize=(COL, 2.3))
    x = np.arange(len(seq))
    for i, (n, e) in enumerate(seq):
        c = ORANGE if n.startswith("TS") else BLUE
        ax.plot([i - 0.28, i + 0.28], [e, e], color=c, lw=2, solid_capstyle="round")
        ax.text(i, e + 4, n.replace("TS_", "TS$_{\\rm ") + ("}$" if n.startswith("TS") else ""), ha="center", fontsize=6.5, color=INK)
        ax.text(i, e - 9, f"{e:.0f}", ha="center", fontsize=6, color=INK2)
        if i:
            ax.plot([i - 1 + 0.28, i - 0.28], [seq[i - 1][1], e], color=GRID, lw=0.8, ls="--", zorder=0)
    ax.set_xticks([]); ax.set_ylabel("$E$ (kcal/mol), GFN2-xTB/ALPB")
    ax.set_xlim(-0.6, len(seq) - 0.4)
    ax.spines["bottom"].set_visible(False)
    fig.savefig(fn); plt.close(fig)
    return r


def scan_figure(fn="fig_scans.pdf"):
    fig, axs = plt.subplots(1, 3, figsize=(COL * 2, 1.9), sharey=False)
    order = ["MeDalphos (Ad2P/NMe2)", "tBu2P/NMe2", "iPr2P/NMe2", "iPr2P/N-pyrrolidinyl"]   # L1-L4
    ligcol = {L: c for L, c in zip(order, [BLUE, ORANGE, AQUA, "#6a4ce2"])}
    for ax, key in zip(axs, ["OA", "ATT", "RE"]):
        for r in rows:
            if key == "OA" and r["alkenol"] != rows[0]["alkenol"]:
                continue
            e = [0.0] + list(r["scans"][key])
            ax.plot(range(len(e)), e, color=ligcol[r["ligand"]], lw=0.9, alpha=0.75)
        ax.set_title({"OA": "reverse OA: C$\\cdots$I shortened in I1", "ATT": "attack: O$\\cdots$C shortened in I2",
                      "RE": "RE: C$\\cdots$C shortened in I3"}[key], fontsize=7, color=INK)
        ax.set_xlabel("scan point"); ax.axhline(0, color=GRID, lw=0.6, zorder=0)
    axs[0].set_ylabel("$E - E_{\\rm start}$ (kcal/mol)")
    handles = [plt.Line2D([], [], color=c, lw=1.5) for c in ligcol.values()]
    lab = {"MeDalphos (Ad2P/NMe2)": "L1 (Ad$_2$P/NMe$_2$)", "tBu2P/NMe2": "L2 ($t$Bu$_2$P/NMe$_2$)",
           "iPr2P/NMe2": "L3 ($i$Pr$_2$P/NMe$_2$)", "iPr2P/N-pyrrolidinyl": "L4 ($i$Pr$_2$P/pyrrolidinyl)"}
    fig.legend(handles, [lab[k] for k in ligcol], loc="lower center", ncol=4, frameon=False, fontsize=6.5, bbox_to_anchor=(0.5, -0.12))
    fig.tight_layout(); fig.savefig(fn); plt.close(fig)


def parity_figure(ev, kind="LOO", method="gnn", fn="fig_parity.pdf"):
    Y, P = np.array(ev["y"]), np.array(ev[f"{kind}_{method}"]["pred"])
    fig, axs = plt.subplots(1, 3, figsize=(COL * 2, 2.0))
    for j, (ax, t) in enumerate(zip(axs, M.BARRIERS)):
        lo, hi = min(np.nanmin(Y[:, j]), P[:, j].min()) - 1, max(np.nanmax(Y[:, j]), P[:, j].max()) + 1
        ax.plot([lo, hi], [lo, hi], color=GRID, lw=0.8, zorder=0)
        ok = np.isfinite(Y[:, j])
        ax.scatter(Y[ok, j], P[ok, j], s=14, color=BLUE, edgecolor="white", linewidth=0.6, zorder=2)
        mae = ev[f"{kind}_{method}"]["mae"][t]; base = ev[f"{kind}_mean"]["mae"][t]
        lab = {"rev_OA": "oxidative addition (reverse, from I1)", "dG_ATT": "alkene attack", "dG_RE": "reductive elimination"}[t]
        ax.set_title(f"{lab}\nMAE {mae:.1f} (guess-the-mean {base:.1f})", fontsize=7, color=INK)
        ax.set_xlabel("xTB scan barrier (kcal/mol)")
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    axs[0].set_ylabel("model, held out (kcal/mol)")
    fig.tight_layout(); fig.savefig(fn); plt.close(fig)


def hemi_figure(fn="fig_hemi.pdf"):
    """Au...N hemilability at Au(III) against the RE and attack barriers."""
    fig, axs = plt.subplots(1, 2, figsize=(COL * 2, 1.9))
    h = np.array([r["desc"]["I1_hemi"] for r in rows])
    for ax, t, xv, xl in [(axs[0], "rev_OA", h, "hemilability index at Au(III), I1 (kcal/mol)"), (axs[1], "dE_OA", h, "hemilability index at Au(III), I1 (kcal/mol)")]:
        y = np.array([r[t] for r in rows]); ok = np.isfinite(y); xv, y = xv[ok], y[ok]
        ax.scatter(xv, y, s=14, color=BLUE, edgecolor="white", linewidth=0.6)
        rr = np.corrcoef(xv, y)[0, 1] if y.std() > 0 else np.nan
        ax.set_xlabel(xl); ax.set_ylabel({"rev_OA": "reverse OA barrier from I1 (kcal/mol)", "dE_OA": "$\\Delta E_{\\rm OA}$ (kcal/mol)"}[t])
        ax.set_title(f"Pearson r = {rr:.2f}", fontsize=7, color=INK)
    fig.tight_layout(); fig.savefig(fn); plt.close(fig)


if __name__ == "__main__":
    r = profile_figure(); print("profile:", r["ligand"], r["aryl_iodide"], r["alkenol"]); scan_figure(); hemi_figure()
    ev = json.load(open("results/eval.json"))
    parity_figure(ev)
    print("figures written")
