"""Generate the xTB dataset: every (ligand, aryl iodide, alkenol) cycle -> results/cycles.jsonl
usage: python run_dataset.py [ligand names...]   (default: all)"""
import sys, json, time, os, traceback
from aucycle import build as B
from aucycle import cycle as C

def shared():
    for a in B.ARYL_IODIDES: C.arx_props(a)
    for k in B.ALKENOLS: C.alkenol_props(k)
    C.organic_energy(C.MODEL_BASE); C.organic_energy("c1cc[nH+]cc1", 1)

if __name__ == "__main__":
    ligs = sys.argv[1:] or list(B.LIGANDS)
    if ligs == ["shared"]:
        shared(); sys.exit()
    os.makedirs("results", exist_ok=True)
    for lig in ligs:
        arxs = [a for a in B.ARYL_IODIDES if a != "4-F-C6H4I"]
        arxs = arxs[::-1] if os.environ.get("AUCYCLE_REVERSE") else arxs
        for arx in arxs:
            for alk in B.ALKENOLS:
                t = time.time()
                if os.path.exists(C._cache(f"I3_{lig}_{arx}_{alk}")) and os.path.exists(C._cache(f"I2_{lig}_{arx}_{alk}")):
                    out = f"results/cycles_{lig.replace('/','_').replace(' ','_')}.jsonl"
                    if os.path.exists(out) and any(json.loads(l)["aryl_iodide"] == arx and json.loads(l)["alkenol"] == alk for l in open(out)):
                        continue          # another worker already finished this cycle
                try:
                    r = C.cycle(lig, arx, alk)
                    r["seconds"] = time.time() - t
                    with open(f"results/cycles_{lig.replace('/','_').replace(' ','_')}.jsonl", "a") as f:
                        f.write(json.dumps(r, default=float) + "\n")
                    print(f"{lig} | {arx} | {alk}: span {r['span']:.1f} TDTS {r['TDTS']} ({time.time()-t:.0f}s)", flush=True)
                except Exception:
                    print("FAILED", lig, arx, alk, traceback.format_exc(), flush=True)
