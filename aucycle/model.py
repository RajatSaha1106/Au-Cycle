"""
Cycle-aware, step-by-step feasibility model for ligand-enabled Au(I)/Au(III) oxyarylation.

Input  : one catalytic cycle = (P,N ligand, aryl iodide, alkenol)
           * a molecular graph of the Au(III) pi-complex I2 (ligand + Au + aryl + alkenol), every
             heavy atom tagged with its role (ligand / gold / aryl / alkenol)
           * a vector of cheap GFN2-xTB descriptors taken from the optimised intermediates only
             (Au-N distances, hemilability energies, %V_bur, Au charges, C-I BDE, ...)
Output : one number per elementary step
           * barriers   dG_OA, dG_ATT, dG_RE   (from relaxed scans in training; predicted here)
           * energies   dE_OA, dE_LX, dE_ATT, dE_RE
         and from those, by the energetic-span model, the turnover-determining TS and intermediate.

Delta-learning: give `low` columns (cheap-level values) and the network learns high - low.
With no DFT table it is trained directly on the xTB labels.
"""
from __future__ import annotations
import json, glob, math
import numpy as np
import torch
import torch.nn as nn
from rdkit import Chem
from . import build as B
from .cycle import energetic_span, _alkenol_eta2

# Oxidative addition is learned as its reverse barrier (from I1, always positive and continuous) plus
# dE_OA; the forward barrier max(rev_OA + dE_OA, 0) is rebuilt from them.  Learning the forward barrier
# directly is hopeless at this level: it is floored at zero for most cycles.
BARRIERS = ["rev_OA", "dG_ATT", "dG_RE"]
ENERGIES = ["dE_OA", "dE_LX", "dE_ATT", "dE_RE"]
TARGETS = BARRIERS + ENERGIES
ROLE = {"ligand": 0, "gold": 1, "aryl": 2, "alkenol": 3}
ELEMENTS = [6, 7, 8, 9, 15, 53, 79]


# ----------------------------------------------------------------------------- graphs
def cycle_graph(lig, arx, alk):
    """Heavy-atom graph of I2 with role tags. Returns (node_feats [n,F], edges [2,m], roles [n])."""
    L = B.LIGANDS[lig]; ar, ipso = B.aryl_fragment(B.ARYL_IODIDES[arx])
    alm, c1, c2, o = _alkenol_eta2(B.ALKENOLS[alk][0])
    lig_m = Chem.MolFromSmiles(L)
    n_lig = lig_m.GetNumAtoms()
    # rebuild the same graph assemble() builds, without embedding
    rw = Chem.RWMol(lig_m)
    au = rw.AddAtom(Chem.Atom(79))
    rw.AddBond(au, B._mapidx(lig_m, 1), Chem.BondType.SINGLE); rw.AddBond(au, B._mapidx(lig_m, 2), Chem.BondType.SINGLE)
    roles = [ROLE["ligand"]] * n_lig + [ROLE["gold"]]
    for mol, donors, role in [(ar, [ipso], "aryl"), (alm, [c1, c2], "alkenol")]:
        off = rw.GetNumAtoms()
        for a in mol.GetAtoms():
            na = Chem.Atom(a.GetAtomicNum()); na.SetIsAromatic(a.GetIsAromatic()); rw.AddAtom(na)
            roles.append(ROLE[role])
        for b in mol.GetBonds():
            rw.AddBond(b.GetBeginAtomIdx() + off, b.GetEndAtomIdx() + off, b.GetBondType())
        for d in donors:
            rw.AddBond(au, d + off, Chem.BondType.SINGLE)
    m = rw.GetMol()
    feats = []
    for a, r in zip(m.GetAtoms(), roles):
        f = [float(a.GetAtomicNum() == e) for e in ELEMENTS]
        f += [float(a.GetIsAromatic()), a.GetDegree() / 4.0, float(a.IsInRing())]
        f += [float(r == k) for k in range(4)]
        feats.append(f)
    src, dst = [], []
    for b in m.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx(); src += [i, j]; dst += [j, i]
    return (torch.tensor(feats, dtype=torch.float32), torch.tensor([src, dst], dtype=torch.long),
            torch.tensor(roles, dtype=torch.long))


# ----------------------------------------------------------------------------- network
class MPLayer(nn.Module):
    """GIN-style message passing: h_i' = MLP((1+eps) h_i + sum_j h_j)."""
    def __init__(self, d):
        super().__init__()
        self.eps = nn.Parameter(torch.zeros(1))
        self.mlp = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d))
        self.norm = nn.LayerNorm(d)

    def forward(self, h, edges):
        agg = torch.zeros_like(h).index_add_(0, edges[1], h[edges[0]])
        return self.norm(h + self.mlp((1 + self.eps) * h + agg))


class StepNet(nn.Module):
    """Graph encoder + descriptor encoder -> one head per elementary step quantity."""
    def __init__(self, n_node, n_desc, n_out, d=48, layers=3, use_graph=True, dropout=0.1):
        super().__init__()
        self.use_graph = use_graph
        self.embed = nn.Linear(n_node, d)
        self.layers = nn.ModuleList([MPLayer(d) for _ in range(layers)])
        g_dim = 4 * d if use_graph else 0          # one pooled vector per role
        self.desc = nn.Sequential(nn.Linear(n_desc, d), nn.SiLU())
        self.trunk = nn.Sequential(nn.Dropout(dropout), nn.Linear(g_dim + d, d), nn.SiLU())
        self.heads = nn.ModuleList([nn.Linear(d, 1) for _ in range(n_out)])   # one head per step

    def encode_batch(self, graphs):
        """Disjoint union of the graphs; mean-pool each (graph, role) group."""
        xs, es, seg, off = [], [], [], 0
        for g, (x, e, r) in enumerate(graphs):
            xs.append(x); es.append(e + off); seg.append(g * 4 + r); off += x.shape[0]
        x, e, seg = torch.cat(xs), torch.cat(es, 1), torch.cat(seg)
        h = self.embed(x)
        for lay in self.layers:
            h = lay(h, e)
        n = len(graphs) * 4
        tot = torch.zeros(n, h.shape[1]).index_add_(0, seg, h)
        cnt = torch.zeros(n).index_add_(0, seg, torch.ones(len(seg))).clamp(min=1).unsqueeze(1)
        return (tot / cnt).view(len(graphs), -1)

    def forward(self, graphs, desc):
        z = self.desc(desc)
        if self.use_graph:
            z = torch.cat([self.encode_batch(graphs), z], 1)
        t = self.trunk(z)
        return torch.cat([h(t) for h in self.heads], 1)


# ----------------------------------------------------------------------------- data
def load(results_glob="results/cycles_*.jsonl"):
    rows, seen = [], set()
    for f in sorted(glob.glob(results_glob)):
        for l in open(f):
            r = json.loads(l); key = (r["ligand"], r["aryl_iodide"], r["alkenol"])
            if key not in seen:                     # two workers may finish the same cycle
                seen.add(key); rows.append(r)
    return rows


def arrays(rows, desc_keys=None):
    desc_keys = desc_keys or sorted(rows[0]["desc"])
    X = np.array([[r["desc"][k] for k in desc_keys] for r in rows], float)
    Y = np.array([[r[t] for t in TARGETS] for r in rows], float)
    return X, Y, desc_keys


class Scaler:
    def fit(self, A):
        self.m, self.s = np.nanmean(A, 0), np.nanstd(A, 0) + 1e-6; return self
    def t(self, A):
        # clip: a held-out ligand can sit far outside the training range of a ligand descriptor
        # that was (nearly) constant in training; unclipped, that one feature would dominate
        return np.clip((A - self.m) / self.s, -5, 5)
    def inv(self, A): return A * self.s + self.m


def train(rows, idx, use_graph=True, epochs=600, seed=0, low=None, wd=1e-3, lr=3e-3):
    """Train on rows[idx]. low: optional array of cheap-level targets (Delta-learning)."""
    torch.manual_seed(seed); np.random.seed(seed)
    X, Y, keys = arrays(rows)
    target = Y - low if low is not None else Y
    sx, sy = Scaler().fit(X[idx]), Scaler().fit(target[idx])
    graphs = [cycle_graph(r["ligand"], r["aryl_iodide"], r["alkenol"]) for r in rows]
    net = StepNet(graphs[0][0].shape[1], X.shape[1], Y.shape[1], use_graph=use_graph)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    xt = torch.tensor(sx.t(X), dtype=torch.float32); yt = torch.tensor(sy.t(target), dtype=torch.float32)
    tr = torch.tensor(idx)
    mask = torch.isfinite(yt[tr]); ytr = torch.nan_to_num(yt[tr])     # rejected scans carry NaN: masked out
    for ep in range(epochs):
        net.train(); opt.zero_grad()
        pred = net([graphs[i] for i in idx], xt[tr])
        loss = (((pred - ytr) ** 2) * mask).sum() / mask.sum()
        loss.backward(); opt.step()
    net.eval()

    def predict(j):
        with torch.no_grad():
            p = sy.inv(net([graphs[i] for i in j], xt[torch.tensor(j)]).numpy())
        return p + (low[j] if low is not None else 0.0)
    return predict


def ridge_predict(rows, tr, te, alpha=3.0):
    X, Y, _ = arrays(rows)
    sx, sy = Scaler().fit(X[tr]), Scaler().fit(Y[tr])
    out = np.zeros((len(te), Y.shape[1]))
    for j in range(Y.shape[1]):
        ok = [i for i in tr if np.isfinite(Y[i, j])]
        A = sx.t(X[ok]); b = (Y[ok, j] - sy.m[j]) / sy.s[j]
        w = np.linalg.solve(A.T @ A + alpha * np.eye(A.shape[1]), A.T @ b)
        out[:, j] = sx.t(X[te]) @ w * sy.s[j] + sy.m[j]
    return out


def tdts_from(pred_row):
    """Energetic span from predicted [dG_OA, dG_ATT, dG_RE, dE_OA, dE_LX, dE_ATT, dE_RE]."""
    rOA, gATT, gRE, eOA, eLX, eATT, eRE = pred_row
    gOA = max(rOA + eOA, 0.0)
    s1 = eOA; s2 = s1 + eLX; s3 = s2 + eATT; s4 = s3 + eRE
    states = [("I0", 0.0), ("I1", s1), ("I2", s2), ("I3", s3)]
    ts = [("TS_OA", max(gOA, 0), 0), ("TS_ATT", s2 + max(gATT, 0), 2), ("TS_RE", s3 + max(gRE, 0), 3)]
    return energetic_span(states, ts, s4)


def diagnose(pred_row, names=("oxidative addition", "alkene attack", "reductive elimination")):
    """Plain-language verdict for one cycle."""
    span, tdts, tdi = tdts_from(pred_row)
    g = dict(zip(["TS_OA", "TS_ATT", "TS_RE"], [max(pred_row[0] + pred_row[3], 0.0), pred_row[1], pred_row[2]]))
    lim = {"TS_OA": names[0], "TS_ATT": names[1], "TS_RE": names[2]}[tdts]
    easy = [n for n, k in zip(names, ["TS_OA", "TS_ATT", "TS_RE"]) if k != tdts and g[k] < 12]
    msg = f"{lim} limits turnover (span {span:.1f} kcal/mol, from {tdi})"
    if easy:
        msg += "; " + " and ".join(easy) + " look easy"
    return msg
