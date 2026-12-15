"""Validate the whole pipeline on a SMALL SUBSET OF YOUR REAL DATA before the full run (about 5-15 min).
Uses no synthetic data: the only inputs are your ApolloScape / HighD files. Smoke-run outputs go to
cache_val/ and results_val/ and are tagged SMOKE; never report them.

  python validate_pipeline.py --datasets apolloscape highd

Stages
  A  loaders      data_prep on a few real files -> shape/finite/range/leakage checks, speed statistics to eyeball
  B  metrics      ADE/FDE implementation vs an independent numpy computation (constant-velocity baseline)
  C  GRIP++       forward pass on a real batch (shapes, finite), gradient check, overfit one real batch (loss must fall)
  D  adversary    VAE reconstruction, zero-attack identity, manipulation touches only valid agents, ADE rises under a large shift
  E  end-to-end   run_experiment.py --smoke --limit 96 on the real subset, then check every expected key is present and finite
Exit code 0 only if every hard check passes.
"""
import argparse, glob, json, math, os, subprocess, sys
import numpy as np
import torch
from config import DATASETS, OBS, PRED

results = []
def check(name, cond, info=""):
    results.append((name, bool(cond)))
    print(("[PASS] " if cond else "[FAIL] ") + name + (f"  ({info})" if info else ""), flush=True)
    return cond


def finite(x):
    return bool(np.isfinite(np.asarray(x, dtype=float)).all())


def stage_loaders(ds, cache):
    print(f"\n--- A. loaders: {ds}")
    cmd = [sys.executable, "data_prep.py", "--dataset", ds, "--out", cache, "--fast", "--max_train", "160", "--max_test", "64"]
    p = subprocess.run(cmd, capture_output=True, text=True)
    print(p.stdout[-600:], p.stderr[-800:])
    if not check(f"{ds}: data_prep ran", p.returncode == 0, f"rc={p.returncode}"):
        return False
    meta = json.load(open(os.path.join(cache, f"{ds}_meta.json")))
    dt = 0.5 if ds == "apolloscape" else 12 / 25
    for sp in ("train", "test"):
        z = np.load(os.path.join(cache, f"{ds}_{sp}.npz"))
        pos, head, valid = z["pos"], z["head"], z["valid"]
        check(f"{ds}/{sp}: shapes", pos.shape[2:] == (OBS + PRED, 2) and pos.shape[:2] == valid.shape and head.shape == pos.shape[:3], str(pos.shape))
        check(f"{ds}/{sp}: finite", finite(pos[valid]) and finite(head[valid]))
        check(f"{ds}/{sp}: every window has >=2 valid agents", bool((valid.sum(1) >= 2).all()), f"min={valid.sum(1).min()}")
        check(f"{ds}/{sp}: padded slots are zero", bool(np.all(pos[~valid] == 0)))
        sp_ = np.linalg.norm(np.diff(pos[valid], axis=1), axis=-1) / dt
        print(f"      speed m/s  median={np.median(sp_):.2f} p95={np.percentile(sp_,95):.2f} max={sp_.max():.2f}   "
              f"agents/window={valid.sum(1).mean():.1f}   |pos| max={np.abs(pos[valid]).max():.1f} m")
        check(f"{ds}/{sp}: speeds plausible (median in 0.1-45, max<80 m/s)", 0.1 < np.median(sp_) < 45 and sp_.max() < 80)
        jump = np.abs(np.diff(pos[valid], axis=1)).max()
        check(f"{ds}/{sp}: no teleport jumps (max step < 60 m)", jump < 60, f"{jump:.1f}")
    ztr, zte = np.load(os.path.join(cache, f"{ds}_train.npz")), np.load(os.path.join(cache, f"{ds}_test.npz"))
    sf = meta["split_files"]
    check(f"{ds}: train/test sources disjoint", not (set(sf["train"]) & set(sf["test"])), f"{sf['train'][:3]} | {sf['test'][:3]}")
    return True


def stage_metrics_model_adv(ds, cache):
    import common as C
    import adversary as ADV
    tr, meta = C.load_split(cache, ds, "train")
    te, _ = C.load_split(cache, ds, "test", rescale=tr.rescale)
    rs, V = tr.rescale, tr.V
    print(f"\n--- B. metrics: {ds} (train {tr.N}, test {te.N}, V={V}, rescale={rs:.4f})")
    check(f"{ds}: tensors finite", finite(tr.X) and finite(tr.Y) and finite(tr.A))
    check(f"{ds}: tensor shapes", tuple(tr.X.shape[1:]) == (4, OBS, V) and tuple(tr.Y.shape[1:]) == (2, PRED, V) and tuple(tr.A.shape[1:]) == (3, V, V))
    z = np.load(os.path.join(cache, f"{ds}_test.npz"))
    pos, valid = z["pos"], z["valid"]
    ade_cv, fde_cv = C.agent_errors("cv", te.X, te.A, te.Y, te.valid, rs)
    # independent numpy constant-velocity: last observed displacement repeated
    ref_a, ref_f = [], []
    for n in range(len(pos)):
        for v in range(V):
            if not valid[n, v]: continue
            vel = pos[n, v, OBS - 1] - pos[n, v, OBS - 2]
            pred = pos[n, v, OBS - 1] + vel * np.arange(1, PRED + 1)[:, None]
            e = np.linalg.norm(pred - pos[n, v, OBS:], axis=1)
            ref_a.append(e.mean()); ref_f.append(e[-1])
    check(f"{ds}: ADE/FDE code == independent numpy CV computation",
          np.allclose(ade_cv, ref_a, rtol=1e-3, atol=1e-3) and np.allclose(fde_cv, ref_f, rtol=1e-3, atol=1e-3),
          f"CV ADE {ade_cv.mean():.3f} FDE {fde_cv.mean():.3f} vs numpy {np.mean(ref_a):.3f}/{np.mean(ref_f):.3f}")

    print(f"\n--- C. GRIP++ on a real batch: {ds}")
    C.seed_all(0)
    m = C.GRIPpp(V).to(C.DEV)
    idx = torch.arange(min(8, tr.N))
    x, a, y, v = tr.X[idx].to(C.DEV), tr.A[idx].to(C.DEV), tr.Y[idx].to(C.DEV), tr.valid[idx].to(C.DEV)
    pred, mean, var, unc = C.forward(m, x, a, y)
    check(f"{ds}: forward shapes", tuple(pred.shape) == tuple(y.shape), str(tuple(pred.shape)))
    check(f"{ds}: forward finite", finite(pred.detach().cpu()) and all(finite(t.detach().cpu()) for t in unc))
    loss = C.masked_mse(pred, y, v) + 0.01 * C.evidential_loss(y, unc)
    loss.backward()
    gn = math.sqrt(sum(float(p.grad.norm()) ** 2 for p in m.parameters() if p.grad is not None))
    check(f"{ds}: gradients finite and non-zero", finite(gn) and gn > 0, f"|g|={gn:.3g}")
    m2 = C.GRIPpp(V).to(C.DEV)
    hist = []
    C.train(m2, tr.X[idx], tr.A[idx], tr.Y[idx], tr.valid[idx], 40, batch=8, lr=2e-3, tag="overfit", hist=hist)
    check(f"{ds}: training loop reduces loss on one real batch (>=20%)", hist[-1]["loss"] < 0.8 * hist[0]["loss"],
          f"{hist[0]['loss']:.4f} -> {hist[-1]['loss']:.4f}")

    print(f"\n--- D. adversary on real data: {ds}")
    D = tr.d_obs[tr.valid].reshape(-1, 10)
    vae = ADV.train_vae(D, 16, 5, cdl=False, tag="val-vae")
    gs = ADV.GenSet(vae, C.subset(te, torch.arange(min(32, te.N))), 0)
    w = gs.dev_win
    rec = gs.gen_dobs(torch.zeros(vae.action_dim), torch.full((16,), -20.0))       # ~zero noise => reconstruction
    err = float((rec[w.valid] - w.d_obs[w.valid]).abs().mean()); base = float(w.d_obs[w.valid].abs().mean())
    print(f"      VAE reconstruction |err|={err:.4f} vs |signal|={base:.4f} (5 epochs only)")
    check(f"{ds}: VAE reconstruction beats predicting zero", err < base)
    big = gs.gen_dobs(torch.full((vae.action_dim,), 3.0), torch.zeros(16))
    check(f"{ds}: manipulation leaves padded slots untouched", bool(torch.all(big[~w.valid] == w.d_obs[~w.valid])))
    Xc = w.X
    Xa = gs.gen_X(torch.full((vae.action_dim,), 3.0), torch.zeros(16))
    check(f"{ds}: attacked X has same shape, differs from clean", Xa.shape == Xc.shape and float((Xa - Xc).abs().max()) > 1e-3)
    ac = C.agent_errors("cv", Xc, w.A, w.Y, w.valid, rs)[0].mean(); aa = C.agent_errors("cv", Xa, w.A, w.Y, w.valid, rs)[0].mean()
    print(f"      CV ADE clean {ac:.3f} -> large-latent-shift attack {aa:.3f}")
    check(f"{ds}: a large latent shift changes CV ADE", abs(aa - ac) > 1e-4)
    return True


def stage_e2e(datasets, cache, out):
    print(f"\n--- E. end-to-end smoke run on the real subset: {datasets}")
    cmd = [sys.executable, "-u", "run_experiment.py", "--datasets", *datasets, "--seeds", "0", "--cache", cache, "--out", out,
           "--limit", "96", "--smoke", "--force", "--budget_minutes", "30"]
    p = subprocess.run(cmd)
    check("run_experiment --smoke exit code 0", p.returncode == 0, f"rc={p.returncode}")
    need_top = ["clean_test_original", "clean_test_cv", "variants", "complete", "baseline", "fingerprint", "stage_times_s"]
    need_var = ["status", "game_iterations_completed", "secure_epochs_completed", "original", "game", "secure", "cv", "random_control", "cost_l2", "rtd", "attack_gain_over_random_ade", "stage_times_s"]
    for ds in datasets:
        f = os.path.join(out, f"{ds}_seed0_SMOKE.json")
        if not check(f"{ds}: result file written", os.path.exists(f), f): continue
        r = json.load(open(f))
        check(f"{ds}: top-level keys", all(k in r for k in need_top))
        check(f"{ds}: all variants completed", r.get("complete") is True, str(list(r["variants"])))
        check(f"{ds}: baseline fully trained (epochs completed == requested)",
              r["baseline"]["status"] == "complete" and r["baseline"]["epochs_completed"] == r["baseline"]["epochs_requested"])
        for v, R in r["variants"].items():
            check(f"{ds}/{v}: required keys", all(k in R for k in need_var))
            check(f"{ds}/{v}: status complete, game iterations done == requested",
                  R["status"] == "complete" and R["game_iterations_completed"] == R["game_iterations_requested"] >= 1)
            flat = [R[m][c][k] for m in ("original", "game", "secure", "cv") for c in ("clean", "adv") for k in ("ade", "fde")]
            check(f"{ds}/{v}: all ADE/FDE finite", finite(flat))
        check(f"{ds}: config + raw + checkpoint saved",
              os.path.exists(os.path.join(out, f"config_{ds}_seed0.json")) and bool(glob.glob(os.path.join(out, "raw", f"{ds}_seed0_*.npz")))
              and os.path.exists(os.path.join(out, "ckpt", f"{ds}_seed0_SMOKE_base.pt")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["apolloscape", "highd"])
    ap.add_argument("--cache", default="cache_val"); ap.add_argument("--out", default="results_val")
    ap.add_argument("--skip_e2e", action="store_true")
    a = ap.parse_args()
    if not torch.cuda.is_available():
        sys.exit("CUDA required.")
    ok_ds = []
    for ds in a.datasets:
        if stage_loaders(ds, a.cache):
            stage_metrics_model_adv(ds, a.cache); ok_ds.append(ds)
    if ok_ds and not a.skip_e2e:
        stage_e2e(ok_ds, a.cache, a.out)
    bad = [n for n, c in results if not c]
    print(f"\n{len(results)-len(bad)}/{len(results)} checks passed")
    if bad:
        print("FAILED:\n  " + "\n  ".join(bad)); sys.exit(1)
    print("VALIDATION PASSED - safe to start the full run (these outputs are smoke tests, do not report them).")


if __name__ == "__main__":
    main()
