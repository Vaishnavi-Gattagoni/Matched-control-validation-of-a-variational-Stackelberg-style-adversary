"""Run this FIRST (takes seconds). It checks the environment and the raw-data layout and does one
forward pass of GRIP++ on an all-zero tensor purely to verify shapes. It produces no results."""
import os, sys, glob
from config import DATASETS, OBS, PRED
ok = True
def say(msg, good=True):
    global ok
    ok &= good
    print(("[ OK ] " if good else "[FAIL] ") + msg)

try:
    import torch, numpy, scipy, pandas
    say(f"torch {torch.__version__}, numpy {numpy.__version__}, scipy {scipy.__version__}, pandas {pandas.__version__}")
except Exception as e:
    say(f"imports: {e}", False); sys.exit(1)
say(f"CUDA available: {torch.cuda.is_available()} " + (torch.cuda.get_device_name(0) if torch.cuda.is_available() else ""), torch.cuda.is_available())
if torch.cuda.is_available():
    import common as C
    for V in (24, 60):
        m = C.GRIPpp(V).to(C.DEV)
        x = torch.zeros(2, 4, OBS, V, device=C.DEV); A = torch.zeros(2, 3, V, V, device=C.DEV); y = torch.zeros(2, 2, PRED, V, device=C.DEV)
        out = C.forward(m, x, A, y)
        say(f"GRIP++ forward V={V}: pred {tuple(out[0].shape)}, uncertainty params {[tuple(t.shape) for t in out[3]]}")
    free, tot = torch.cuda.mem_get_info()
    say(f"GPU memory free/total: {free/2**30:.1f}/{tot/2**30:.1f} GiB")

a = DATASETS["apolloscape"]
fs = sorted(glob.glob(os.path.join(a["raw_dir"], "*.txt")))
say(f"ApolloScape: {len(fs)} .txt files in {a['raw_dir']}", len(fs) > 0)
if fs:
    import numpy as np
    d = np.genfromtxt(fs[0], delimiter=" ")
    say(f"  first file shape {d.shape} (need >=10 columns: frame,id,type,x,y,z,len,wid,hei,heading); NaN cells: {int(np.isnan(d).sum())}",
        d.ndim == 2 and d.shape[1] >= 10 and not np.isnan(d[:, [0, 1, 2, 3, 4, 9]]).any())
    fr = np.unique(d[:, 0]); say(f"  unique frames {len(fr)}, frame-id step {np.unique(np.diff(fr))[:5]} (expect constant, 0.5 s apart)")
h = DATASETS["highd"]
need = ["frame", "id", "x", "y", "width", "height", "xVelocity", "yVelocity"]
for r in h["train_recordings"] + h["test_recordings"]:
    p = os.path.join(h["raw_dir"], f"{r}_tracks.csv")
    if not os.path.exists(p):
        say(f"HighD {r}_tracks.csv missing in {h['raw_dir']}", False); continue
    cols = list(pandas.read_csv(p, nrows=2).columns)
    miss = [c for c in need if c not in cols]
    say(f"HighD {r}_tracks.csv columns ok" if not miss else f"HighD {r}: missing {miss}", not miss)
    mp = os.path.join(h["raw_dir"], f"{r}_recordingMeta.csv")
    if os.path.exists(mp):
        m = pandas.read_csv(mp)
        fps = m["frameRate"].iloc[0] if "frameRate" in m.columns else None
        say(f"  frameRate={fps} (config assumes 25 Hz, sub_step={h['sub_step']})", fps == 25)
print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED - fix before running data_prep.py")
