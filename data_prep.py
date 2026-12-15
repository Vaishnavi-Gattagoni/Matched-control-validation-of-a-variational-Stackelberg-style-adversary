"""Build unified window files (.npz) from raw ApolloScape / HighD data.

Unified format  (N windows, V=num_node agent slots, T=12 frames):
  pos   (N,V,12,2) float32  metres, scene-centred (centroid of agents at last observed frame removed)
  head  (N,V,12)   float32  heading (rad). ApolloScape: given. HighD: from velocity.
  valid (N,V)      bool     agent slot is real AND observed in all 12 frames
  split, dataset   stored in meta.json next to the npz

Only agents visible in ALL 12 frames are kept (complete trajectories), so no masking is needed
inside the model. This mirrors require_one_complete / complete traces in Driving_Code but is
stricter; state this in the paper.
Usage:  python data_prep.py --dataset apolloscape|highd [--out cache]
"""
import argparse, json, os, sys
import numpy as np
from config import DATASETS, SEQ


def _pack(windows, V):
    """windows: list of (ids_pos (k,12,2), ids_head (k,12)) -> padded arrays"""
    N = len(windows)
    pos = np.zeros((N, V, SEQ, 2), np.float32)
    head = np.zeros((N, V, SEQ), np.float32)
    valid = np.zeros((N, V), bool)
    for n, (p, h) in enumerate(windows):
        k = min(len(p), V)
        centre = p[:, SEQ // 2 - 1].mean(0)          # centroid of ALL agents at last observed frame (index 5)
        order = np.argsort(np.linalg.norm(p[:, SEQ // 2 - 1] - centre, axis=1))[:k]
        pos[n, :k] = p[order] - centre
        head[n, :k] = h[order]
        valid[n, :k] = True
    return pos, head, valid


# ---------------------------------------------------------------- ApolloScape
def apollo_windows(path, stride, min_agents=2):
    d = np.genfromtxt(path, delimiter=" ")
    if d.ndim != 2 or d.shape[1] < 10:
        raise ValueError(f"{path}: expected >=10 whitespace-separated columns, got shape {d.shape}")
    d = d[~(d[:, 2] == 5)]                       # drop 'others' class, as Driving_Code does
    frames = np.unique(d[:, 0])
    by_frame = {}
    for f in frames:
        rows = d[d[:, 0] == f]
        by_frame[f] = {int(r[1]): (r[3], r[4], r[9]) for r in rows}
    out = []
    for s in range(0, len(frames) - SEQ + 1, stride):
        fr = frames[s:s + SEQ]
        if np.any(np.diff(fr) != np.diff(fr)[0]):     # require equally spaced frames
            continue
        ids = set(by_frame[fr[0]])
        for f in fr[1:]:
            ids &= set(by_frame[f])
        ids = sorted(ids)
        if len(ids) < min_agents:
            continue
        p = np.array([[by_frame[f][i][:2] for f in fr] for i in ids], np.float32)
        h = np.array([[by_frame[f][i][2] for f in fr] for i in ids], np.float32)
        out.append((p, h))
    return out


def prep_apollo(cfg, rng):
    files = sorted(f for f in os.listdir(cfg["raw_dir"]) if f.endswith(".txt"))
    if cfg.get("max_files"):
        files = files[:cfg["max_files"]]
    if not files:
        sys.exit(f"No .txt files in {cfg['raw_dir']}")
    ntest = max(1, len(files) // 5)                 # split by FILE (no window leakage across splits)
    split = {"train": files[:-ntest], "test": files[-ntest:]}
    res = {}
    for name, fl in split.items():
        wins = []
        for f in fl:
            wins += apollo_windows(os.path.join(cfg["raw_dir"], f), cfg["win_stride"])
        res[name] = wins
    return res, split


# ---------------------------------------------------------------- HighD
HIGHD_NEEDED = {"frame", "id", "x", "y", "width", "height", "xVelocity", "yVelocity"}


def highd_windows(rec_dir, rec, cfg, rng, cap):
    import pandas as pd
    tr = pd.read_csv(os.path.join(rec_dir, f"{rec}_tracks.csv"))
    miss = HIGHD_NEEDED - set(tr.columns)
    if miss:
        sys.exit(f"{rec}_tracks.csv missing columns {miss}; found {list(tr.columns)}")
    tr = tr.sort_values(["frame", "id"])
    # HighD x,y = top-left of bounding box -> convert to box centre
    tr["cx"] = tr["x"] + tr["width"] / 2.0
    tr["cy"] = tr["y"] + tr["height"] / 2.0
    tr["hd"] = np.arctan2(tr["yVelocity"], tr["xVelocity"])
    g = {int(k): v for k, v in tr.groupby("frame")}
    frames = np.array(sorted(g))
    step = cfg["sub_step"]
    span = step * (SEQ - 1)
    starts = frames[(frames + span) <= frames.max()][::cfg["win_hop"]]
    rng.shuffle(starts)
    out = []
    for s in starts:
        fr = [int(s + i * step) for i in range(SEQ)]
        if any(f not in g for f in fr):
            continue
        ids = set(g[fr[0]]["id"])
        for f in fr[1:]:
            ids &= set(g[f]["id"])
        ids = sorted(ids)
        if len(ids) < 2:
            continue
        idx = [g[f].set_index("id").loc[ids] for f in fr]
        p = np.stack([np.stack([t["cx"].values, t["cy"].values], 1) for t in idx], 1).astype(np.float32)
        h = np.stack([t["hd"].values for t in idx], 1).astype(np.float32)
        out.append((p, h))
        if len(out) >= cap:
            break
    return out


def prep_highd(cfg, rng):
    res, split = {}, {"train": cfg["train_recordings"], "test": cfg["test_recordings"]}
    for name, recs in split.items():
        cap_total = cfg["max_train"] if name == "train" else cfg["max_test"]
        per = int(np.ceil(cap_total / len(recs)))
        wins = []
        for r in recs:
            wins += highd_windows(cfg["raw_dir"], r, cfg, rng, per)
        res[name] = wins
    return res, split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=list(DATASETS))
    ap.add_argument("--out", default="cache")
    ap.add_argument("--raw_dir", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_train", type=int, default=None)
    ap.add_argument("--max_test", type=int, default=None)
    ap.add_argument("--fast", action="store_true", help="few files/recordings only (pipeline validation on real data)")
    a = ap.parse_args()
    cfg = dict(DATASETS[a.dataset])
    if a.max_train: cfg["max_train"] = a.max_train
    if a.max_test: cfg["max_test"] = a.max_test
    if a.fast:
        cfg["train_recordings"] = cfg.get("train_recordings", [])[:1]
        cfg["test_recordings"] = cfg.get("test_recordings", [])[:1]
        cfg["max_files"] = 5
    if a.raw_dir:
        cfg["raw_dir"] = a.raw_dir
    rng = np.random.RandomState(a.seed)
    res, split = (prep_apollo if a.dataset == "apolloscape" else prep_highd)(cfg, rng)
    os.makedirs(a.out, exist_ok=True)
    meta = {"dataset": a.dataset, "num_node": cfg["num_node"], "neighbor_dist": cfg["neighbor_dist"],
            "split_files": split, "seed": a.seed}
    for name, wins in res.items():
        cap = cfg["max_train"] if name == "train" else cfg["max_test"]
        if len(wins) > cap:
            sel = rng.choice(len(wins), cap, replace=False)
            wins = [wins[i] for i in sorted(sel)]
        if not wins:
            sys.exit(f"No usable windows for split={name}. Check raw_dir / file format.")
        pos, head, valid = _pack(wins, cfg["num_node"])
        np.savez_compressed(os.path.join(a.out, f"{a.dataset}_{name}.npz"), pos=pos, head=head, valid=valid)
        meta[f"n_{name}"] = len(wins)
        meta[f"agents_per_window_{name}"] = float(valid.sum(1).mean())
        print(f"[prep] {a.dataset}/{name}: windows={len(wins)} mean agents/window={valid.sum(1).mean():.1f}")
    json.dump(meta, open(os.path.join(a.out, f"{a.dataset}_meta.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
