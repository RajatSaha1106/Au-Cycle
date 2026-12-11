# Au-Cycle:


**Cycle-aware machine learning of elementary-step feasibility in ligand-enabled Au(I)/Au(III) catalysis**

`aucycle` predicts, for every elementary step of a gold-catalysed catalytic cycle, how hard that step is, and then names the step that limits turnover. It does this from cheap descriptors of the catalytic intermediates, without searching for transition states. The first application is the (P,N)Au-catalysed 1,2-oxyarylation of alkenols with aryl iodides.

```
Ar–I  +  alkenol  ──[(P,N)Au]+, Ag+──▶  2-benzyl oxacycle

   I0 [(P,N)Au]+ ──OA──▶ I1 [(P,N)Au(Ar)I]+ ──Ag+, alkene──▶ I2 [(P,N)Au(Ar)(η2-alkenol)]2+
    ▲                                                                  │
    └────────── RE ◀──── I3 [(P,N)Au(Ar)(CH2R)]+ ◀──── anti-oxyauration (ATT)
```

The model predicts three barriers (OA, ATT, RE) and four step energies. The energetic-span model then turns those seven numbers into a turnover-determining transition state (TDTS) and a one-line verdict, for example:

```
reductive elimination limits turnover (span 5.0 kcal/mol, from I3); oxidative addition and alkene attack look easy
```

This repository accompanies the paper *A Cycle-Aware Machine-Learning Model of Elementary-Step Feasibility in Ligand-Enabled Au(I)/Au(III) Alkene Oxyarylation* (R. S. Saha, 2026). The LaTeX source is in `paper/`.

---

## What it does

1. **Builds the cycle.** For each combination of ligand, aryl iodide and alkenol, it assembles the four intermediates I0–I3 on a square-planar template. The aryl group is placed *trans* to N, the isomer DFT finds most stable. Each intermediate is then optimised with GFN2-xTB using ALPB implicit solvent (CH₂Cl₂).
2. **Computes descriptors.** These include Au···N and Au···P distances, a **hemilability index** (the energy needed to pull the N donor out to 3.8 Å), %V<sub>bur</sub>, xTB charges on Au and on the alkene carbon, the C–I bond dissociation energy, and orbital energies of the substrates.
3. **Labels the barriers.** Relaxed scans along the bond being made or broken give the training labels: C···I in I1 (oxidative addition, scanned in reverse), O···C in I2 and C···C in I3. Scans that never cross a maximum, or that climb more than 45 kcal/mol, are rejected and masked during training.
4. **Learns the steps.** *StepNet* combines a role-tagged molecular graph of I2 (three GIN-style message-passing layers, pooled separately for ligand, gold, aryl and alkenol) with an encoder for the descriptors. It has one output head per step quantity.
5. **Diagnoses the cycle.** Predicted barriers and step energies go into the energetic-span model, which returns the TDTS, the turnover-determining intermediate and a verdict in plain language.
6. **Corrects towards DFT (Δ-learning).** Supply higher-level barriers for a subset of cycles, and the same network learns the high − low correction.

## Results (32 cycles, GFN2-xTB labels)

Errors are leave-one-cycle-out mean absolute errors in kcal/mol, each compared with a model that always predicts the training-set average.

| Quantity | Ridge | StepNet (graph + descriptors) | Always the mean |
|---|---|---|---|
| Oxidative addition, reverse barrier | 0.8 | 0.8 | 1.4 |
| Oxidative addition, reaction energy | 0.9 | 1.0 | 2.4 |
| Oxyauration barrier | 6.9 | 7.5 | 4.9 |
| Reductive-elimination barrier | 0.9 | 1.0 | 0.7 |
| TDTS identified correctly | 0.44 | 0.53 | 0.62 |

- **Oxidative addition is learned.** The hemilability index of I1 correlates with the reverse oxidative-addition barrier at *r* = 0.84.
- **Oxyauration labels are dominated by conformational noise.** A purely additive model also fails on them, so the noise is in the labels rather than missing from the features.
- **Reductive-elimination barriers barely vary at the xTB level** (standard deviation 1.0 kcal/mol), so there is little to learn.
- **GFN2-xTB and DFT disagree on the bottleneck.** Published DFT finds reductive elimination rate-limiting at about 18 kcal/mol (Rigoulet, Miqueu, Bourissou, *Chem. Eur. J.* **2022**, *28*, e202202110). Treat cross-step comparisons as unreliable until the Δ-layer has been trained on DFT barriers.

## Installation

Tested with Python 3.13.

```bash
git clone https://github.com/<your-username>/aucycle.git
cd aucycle
pip install rdkit tblite torch numpy scipy matplotlib cairosvg
```

| Package | Tested version | Used for |
|---|---|---|
| `tblite` | 0.8.0 | GFN2-xTB energies, gradients, ALPB solvation |
| `rdkit` | 2026.09.3 | structure assembly, graphs, 2D drawings |
| `torch` | 2.15.0 | StepNet (runs on CPU) |
| `numpy`, `scipy` | 2.5.3, 1.18.1 | optimisation, linear algebra |
| `matplotlib`, `cairosvg` | 3.11.2, 2.9.1 | figures and structure PDFs |

## Quick start

```bash
# 1. Code checks (graph building, forward pass, Δ-learning on synthetic data)
python tests_model.py

# 2. Diagnose a cycle (four optimisations of intermediates, no scans; a few minutes)
python diagnose.py "iPr2P/NMe2" "4-F-C6H4I" "2,2-Me2-pent-4-en-1-ol (5-exo)"
```

`diagnose.py` trains the model on the cycles in `results/` and prints the predicted barrier of each step, together with the verdict.

## Reproducing the paper

```bash
# Generate the data set: intermediates and relaxed scans for all 32 cycles.
# Roughly 6 minutes per cycle on one core; about 2 h on 2 cores when ligands run in parallel.
OMP_NUM_THREADS=1 python run_dataset.py "iPr2P/NMe2" "MeDalphos (Ad2P/NMe2)" &
OMP_NUM_THREADS=1 python run_dataset.py "tBu2P/NMe2" "iPr2P/N-pyrrolidinyl" &
wait

python evaluate.py          # LOO / leave-one-ligand-out validation   -> results/eval.json
python pathways.py          # predicted pathways (Figure 4)           -> results/pathways.json
python figures.py           # scans, parity and hemilability figures
python chemfigs.py          # structure drawings for the schemes and chart
python make_numbers.py      # writes every number used in the paper -> paper/numbers.tex

cd paper && pdflatex acs.tex && pdflatex acs.tex
```

Every intermediate is cached in `cache/` as JSON, so an interrupted run picks up where it stopped. The computed data for all 32 cycles ship with the repository, so you can skip the first step and go straight to evaluation.

## Repository layout

```
aucycle/
├── aucycle/
│   ├── build.py        # ligand / aryl iodide / alkenol libraries (mapped SMILES); square-planar assembly
│   ├── xtb.py          # tblite wrapper: single points, restrained L-BFGS, relaxed scans
│   ├── cycle.py        # intermediates I0–I3, descriptors, step energies, scan barriers, energetic span
│   └── model.py        # role-tagged graph, StepNet, Δ-learning, diagnose()
├── run_dataset.py      # generate the xTB data set
├── evaluate.py         # cross-validation against baselines
├── diagnose.py         # verdict for one cycle, no scans
├── pathways.py         # predicted-pathway panels
├── figures.py          # data figures
├── chemfigs.py         # RDKit structure drawings (vector PDF)
├── make_numbers.py     # numbers and table rows for the paper
├── tests_model.py      # code checks
├── results/            # cycles_*.jsonl (one JSON record per cycle), eval.json, pathways.json
├── cache/              # cached intermediates and scans
└── paper/              # LaTeX source (acs.tex), figures, structures
```

Each line of `results/cycles_*.jsonl` holds one cycle: the step energies (`dE_*`), the barriers (`dG_ATT`, `dG_RE`, `rev_OA`, `dG_OA`), the energetic span, TDTS and TDI, all 24 descriptors, and the raw scan profiles.

## Extending the chemical space

Add entries to the dictionaries in `aucycle/build.py`, using atom-mapped SMILES:

| Library | Mapping |
|---|---|
| `LIGANDS` | `[N:1]` on the N donor, `[P:2]` on P, e.g. `C[N:1](C)c1ccccc1[P:2](C(C)C)C(C)C` |
| `ARYL_IODIDES` | `[c:1]` on the ipso carbon, `[I:2]` on iodine, e.g. `Fc1cc[c:1]([I:2])cc1` |
| `ALKENOLS` | `[CH2:1]=[CH:2]...[OH:3]`, plus the ring size of the *exo* cyclisation |

Then run `run_dataset.py` for the new combinations, or call `diagnose.py` directly to predict without scans.

## Δ-learning with DFT barriers

Add DFT barriers for any subset of cycles, under the same keys (`rev_OA`, `dG_ATT`, `dG_RE`), and train with the xTB values as the low level:

```python
from aucycle import model as M
rows = M.load()
X, Y_xtb, _ = M.arrays(rows)
# ... replace the barrier fields of the DFT-labelled rows with DFT values ...
predict = M.train(rows, train_idx, low=Y_xtb)     # learns DFT − xTB
```

The most useful first DFT set is 20–30 transition states for reductive elimination and oxyauration across the four ligands.

## Limitations

- GFN2-xTB electronic energies in implicit solvent; no free-energy corrections.
- One conformer per intermediate. A conformer search on I2 (e.g. with CREST) is the obvious next step for the oxyauration labels.
- Relaxed scans give upper estimates of barriers, not true saddle points.
- Molecular AgI and pyridine stand in for the silver salt and the base. Their absolute contributions mean nothing; only differences between cycles count.
- With 32 cycles the graph encoder adds nothing over the descriptors. It is there for larger data sets.

## Citation

```bibtex
@article{saha2026aucycle,
  author = {Saha, Rajat Shuvra},
  title  = {A Cycle-Aware Machine-Learning Model of Elementary-Step Feasibility in
            Ligand-Enabled Au(I)/Au(III) Alkene Oxyarylation},
  year   = {2026},
  note   = {School of Physical Sciences, National Institute of Science Education and Research (NISER)}
}
```

## License

No license has been chosen yet. Add a `LICENSE` file (MIT and BSD-3-Clause are common choices for research code) before making the repository public.

## Contact

Rajat Shuvra Saha, School of Physical Sciences, National Institute of Science Education and Research (NISER).
