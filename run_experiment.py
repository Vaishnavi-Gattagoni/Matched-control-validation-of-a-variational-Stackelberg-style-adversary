"""Run the differential-game experiment on one or more datasets / seeds under a strict global time budget.

  python run_experiment.py --datasets apolloscape highd --seeds 0 1 2 --cache cache --out results --budget_minutes 140

Integrity rules (v3)
  * A baseline counts as trained ONLY if all `--base_epochs` epochs finished. Interrupted baselines are never saved or
    evaluated; the unit is marked `incomplete_baseline` and the next run retrains from scratch.
  * Each variant has status  complete | time_capped | not_started.  `time_capped` records the stage it stopped at
    (vae | game | secure | evaluation), the number of completed game iterations and secure epochs, and carries NO
    metrics. Only `complete` variants (all game iterations, full secure training, evaluation and RTD done) are ever
    reported. Zero completed game iterations is never a result.
  * Progress is checkpointed (base model, VAE, per-iteration game state) and the same command resumes it.
    Checkpoints carry a fingerprint of every result-relevant argument + data hash and are rejected (renamed
    *.rejected, loudly) on mismatch.
Time budget
  * The budget (`--budget_minutes`) covers data loading, baseline, VAE, game, secure training, evaluation and RTD.
    Deadlines are checked before every training batch, VAE batch, SA candidate and every expensive stage.
  * It is NOT an absolute guarantee: a single batch, a single SA candidate, an evaluation pass, RTD scoring,
    data loading/adjacency construction and checkpoint writing cannot be interrupted. Evaluation/RTD is only started if
    its estimated cost fits; the observed overshoot is recorded in RUN_SUMMARY.json.
"""
import argparse, contextlib, hashlib, json, os, platform, sys, time
import numpy as np
import torch
from config import DEFAULTS
import common as C
from common import DEV
import adversary as ADV

FORMAT_VERSION = 3
FP_KEYS = ["base_epochs", "game_iters", "sa_maxiter", "sa_dims_eval_windows", "secure_epochs", "latent", "vae_epochs",
           "budget_frac", "cost_C", "n_random", "batch", "lr", "limit", "smoke", "no_rtd"]


def cat(*ts):
    return torch.cat(ts, 0)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def env_info():
    d = {"python": sys.version, "platform": platform.platform(), "torch": torch.__version__, "numpy": np.__version__,
         "cuda": torch.version.cuda, "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        d.update(gpu=p.name, gpu_mem_gib=round(p.total_memory / 2 ** 30, 2), cudnn=torch.backends.cudnn.version())
    return d


def jdump(obj, path):
    tmp = path + ".tmp"
    json.dump(obj, open(tmp, "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    os.replace(tmp, path)


def tsave(obj, path):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def reject(path, why):
    new = path + ".rejected"
    os.replace(path, new)
    print(f"[REJECTED] {path}: {why} -> moved to {new}. It will NOT be reused.", flush=True)
    return new


def rand_like(a, g):
    """Random vector with the same support and L2 norm as a."""
    v = torch.zeros_like(a)
    nz = (a != 0).nonzero().flatten()
    if len(nz) == 0:
        return v
    r = torch.randn(len(nz), generator=g)
    v[nz] = r / r.norm() * a.norm()
    return v


def add_times(*ds):
    out = {}
    for d in ds:
        for k, v in (d or {}).items():
            out[k] = out.get(k, 0.0) + v
    return out


def run_unit(a, ds, seed, unit_deadline, hard_deadline):
    t_unit = time.time()
    tag = "_SMOKE" if a.smoke else ""
    final = os.path.join(a.out, f"{ds}_seed{seed}{tag}.json")
    part = final.replace(".json", ".partial.json")
    ckdir = os.path.join(a.out, "ckpt")
    os.makedirs(os.path.join(a.out, "raw"), exist_ok=True); os.makedirs(ckdir, exist_ok=True)
    stage_t = {}

    @contextlib.contextmanager
    def stage(name, d=stage_t):
        t0 = time.time()
        try:
            yield
        finally:
            d[name] = d.get(name, 0.0) + time.time() - t0

    # ------------------------------------------------ data
    C.seed_all(seed)
    with stage("data_load"):
        tr, meta = C.load_split(a.cache, ds, "train")
        te, _ = C.load_split(a.cache, ds, "test", rescale=tr.rescale)
        if a.limit:
            tr = C.subset(tr, torch.arange(min(a.limit, tr.N)))
            te = C.subset(te, torch.arange(min(max(a.limit // 4, 8), te.N)))
    rs, V = tr.rescale, tr.V
    data_files = {sp: os.path.join(a.cache, f"{ds}_{sp}.npz") for sp in ("train", "test")}
    data_hash = {k: sha256(v) for k, v in data_files.items()}
    fp_src = {k: getattr(a, k) for k in FP_KEYS}; fp_src["data"] = data_hash
    fp = hashlib.sha1(json.dumps(fp_src, sort_keys=True).encode()).hexdigest()[:16]
    print(f"\n=== {ds} seed={seed}: train={tr.N} test={te.N} V={V} rescale={rs:.4f} fp={fp} "
          f"unit budget={(unit_deadline - t_unit)/60:.1f} min ===", flush=True)

    # ------------------------------------------------ partial results (resume) with fingerprint check
    res = None
    if os.path.exists(part):
        try:
            r0 = json.load(open(part))
            if r0.get("format_version") == FORMAT_VERSION and r0.get("fingerprint") == fp:
                res = r0; res["resumed"] = True
                print("[resume] partial results found: " + ", ".join(f"{k}={v.get('status')}" for k, v in r0["variants"].items()))
            else:
                reject(part, "format/fingerprint mismatch (different arguments or data)")
        except Exception as e:
            reject(part, f"unreadable ({e})")
    if res is None:
        res = {"format_version": FORMAT_VERSION, "fingerprint": fp, "dataset": ds, "seed": seed, "n_train": tr.N, "n_test": te.N,
               "rescale": rs, "smoke": a.smoke, "limit": a.limit, "resumed": False, "status": "running",
               "baseline": {"status": "pending", "epochs_requested": a.base_epochs, "epochs_completed": 0},
               "variants": {}, "stage_times_s": {}, "runs": []}
    res["runs"].append({"started": env_info()["time"], "unit_budget_min": (unit_deadline - t_unit) / 60})
    jdump({"args": vars(a), "defaults": DEFAULTS, "env": env_info(), "data_meta": meta, "tr_N": tr.N, "te_N": te.N,
           "data_sha256": data_hash, "fingerprint": fp}, os.path.join(a.out, f"config_{ds}_seed{seed}.json"))

    def save_partial():
        res["stage_times_s"] = add_times(res.get("stage_times_prev"), stage_t)
        jdump(res, part)
    res["stage_times_prev"] = res.pop("stage_times_s", {})

    # ------------------------------------------------ 1. baseline GRIP++ : complete epochs only
    base = C.GRIPpp(V).to(DEV)
    ckpt = os.path.join(ckdir, f"{ds}_seed{seed}{tag}_base.pt")
    loaded = False
    if os.path.exists(ckpt):
        ck = torch.load(ckpt, map_location=DEV)
        if ck.get("complete") is True and ck.get("epochs_completed") == a.base_epochs and ck.get("fingerprint") == fp:
            base.load_state_dict(ck["state"]); base.eval(); loaded = True
            res["baseline"].update(status="complete", epochs_completed=ck["epochs_completed"], loaded_from_checkpoint=True)
            print(f"[ckpt] base model loaded ({ck['epochs_completed']}/{a.base_epochs} epochs)")
        else:
            reject(ckpt, f"not a completed baseline for these arguments (complete={ck.get('complete')}, "
                         f"epochs={ck.get('epochs_completed')}/{a.base_epochs}, fingerprint match={ck.get('fingerprint') == fp})")
            res.setdefault("rejected_checkpoints", []).append(ckpt)
    if not loaded:
        C.seed_all(seed)
        info, hist = {}, []
        base_deadline = min(hard_deadline, t_unit + 0.35 * (unit_deadline - t_unit))
        with stage("baseline_train"):
            C.train(base, tr.X, tr.A, tr.Y, tr.valid, a.base_epochs, a.batch, a.lr, tag=f"{ds}/base",
                    deadline=base_deadline, info=info, hist=hist)
        res["baseline"].update(epochs_requested=a.base_epochs, epochs_completed=info["epochs_completed"],
                               interrupted=info["interrupted"], train_history=hist)
        if info["interrupted"] or info["epochs_completed"] < a.base_epochs:
            res["baseline"]["status"] = "incomplete"
            res["status"] = "incomplete_baseline"
            save_partial()
            print(f"[INCOMPLETE] {ds} seed {seed}: baseline trained {info['epochs_completed']}/{a.base_epochs} epochs before "
                  f"the time limit. No checkpoint saved, no results computed. Re-run restarts the baseline from scratch.", flush=True)
            return False
        tsave({"state": base.state_dict(), "rescale": rs, "seed": seed, "complete": True,
               "epochs_completed": info["epochs_completed"], "epochs_requested": a.base_epochs, "fingerprint": fp}, ckpt)
        res["baseline"]["status"] = "complete"

    # ------------------------------------------------ clean evaluation of GRIP++ and CV
    E = lambda m, X: C.agent_errors(m, X, te.A, te.Y, te.valid, rs)
    sm = lambda p: {"ade": float(p[0].mean()), "fde": float(p[1].mean())}
    with stage("clean_eval"):
        t0 = time.time(); e_base_clean = E(base, te.X); t_E = time.time() - t0
        e_cv_clean = E("cv", te.X)
    res["clean_test_original"], res["clean_test_cv"] = sm(e_base_clean), sm(e_cv_clean)
    print("[base] clean test:", res["clean_test_original"], "| CV baseline:", res["clean_test_cv"], flush=True)
    save_partial()

    rtd_thr, t_rtd_per_win = None, 0.0
    if not a.no_rtd:
        with stage("rtd_calibration"):
            ncal = min(tr.N, 400); t0 = time.time()
            sc_cal, _ = ADV.rtd_scores(tr.d_obs[:ncal], tr.valid[:ncal], r=3)
            rtd_thr = ADV.rtd_calibrate(sc_cal, tr.valid[:ncal], 0.95)
            t_rtd_per_win = (time.time() - t0) / ncal
    Dtrain = tr.d_obs[tr.valid].reshape(-1, 10)
    vae_cache = {}

    def get_vae(cdl, dl, st):
        if cdl in vae_cache:
            return vae_cache[cdl], {"epochs_completed": a.vae_epochs}
        path = os.path.join(ckdir, f"{ds}_seed{seed}{tag}_{'cdl' if cdl else 'plain'}_vae.pt")
        if os.path.exists(path):
            ck = torch.load(path, map_location=DEV)
            if ck.get("complete") is True and ck.get("epochs_completed") == a.vae_epochs and ck.get("fingerprint") == fp:
                v = ADV.AdvVAE(latent=a.latent, cdl=cdl).to(DEV); v.load_state_dict(ck["state"]); v.eval()
                for p_ in v.parameters(): p_.requires_grad_(False)
                vae_cache[cdl] = v
                return v, {"epochs_completed": ck["epochs_completed"]}
            reject(path, "VAE checkpoint incomplete or for different arguments")
        C.seed_all(seed * 100 + 50 + int(cdl))
        vinfo = {}
        with stage("vae_train", st):
            v = ADV.train_vae(Dtrain, a.latent, a.vae_epochs, cdl=cdl, deadline=dl, info=vinfo, tag=f"{ds}/{'cdl' if cdl else 'plain'}-vae")
        if v is None:
            return None, vinfo
        tsave({"state": v.state_dict(), "complete": True, "epochs_completed": vinfo["epochs_completed"], "fingerprint": fp}, path)
        vae_cache[cdl] = v
        return v, vinfo

    rng = np.random.RandomState(seed)
    sub_idx = torch.as_tensor(rng.choice(tr.N, min(a.sa_dims_eval_windows, tr.N), replace=False))

    def result_base(var, st, status, stopped_at=None, **kw):
        R = {"status": status, "stopped_at": stopped_at, "game_iterations_requested": a.game_iters,
             "secure_epochs_requested": a.secure_epochs, "vae_epochs_requested": a.vae_epochs,
             "stage_times_s": st}
        R.update(kw)
        return R

    # ------------------------------------------------ 2. variants
    def run_variant(var, vdl):
        vi = a.variants.index(var)
        st = {}
        prev = res["variants"].get(var, {})
        tv = time.time()
        stg = lambda n: stage(n, st)
        C.seed_all(seed * 100 + vi)
        vae, vinfo = get_vae(var == "cdl_sparse", vdl, st)
        if vae is None:
            return result_base(var, add_times(prev.get("stage_times_s"), st), "time_capped", "vae",
                               vae_epochs_completed=vinfo["epochs_completed"], game_iterations_completed=0)
        with stg("genset"):
            gs_sa = ADV.GenSet(vae, C.subset(tr, sub_idx), seed)
            gs_tr, gs_te = ADV.GenSet(vae, tr, seed), ADV.GenSet(vae, te, seed + 1)
        dim, lat = vae.action_dim, vae.latent
        gck = os.path.join(ckdir, f"{ds}_seed{seed}{tag}_{var}_game.pt")
        state = None
        if os.path.exists(gck):
            ck = torch.load(gck, map_location="cpu")
            if ck.get("fingerprint") == fp and ck.get("variant") == var:
                state = ck; print(f"[resume] {var}: game checkpoint with {len(ck['log'])}/{a.game_iters} iterations")
            else:
                reject(gck, "game checkpoint for different arguments")
        game = C.snapshot(base)
        if state:
            a_m, a_s, log, adv_sets, cm, cs = state["a_m"], state["a_s"], state["log"], state["adv_sets"], state["cm"], state["cs"]
            game.load_state_dict(state["game_state"]); game.eval()
        else:
            a_m, a_s, log, adv_sets = torch.zeros(dim), torch.zeros(lat), [], []
            k = max(1, int(round(a.budget_frac * dim)))
            with stg("screening"):
                sc = ((list(range(dim)), list(range(lat))) if var == "dense"
                      else ADV.screen_coords(gs_sa, game, rs, dim, k, deadline=vdl))
            if sc is None:
                return result_base(var, add_times(prev.get("stage_times_s"), st), "time_capped", "game",
                                   game_iterations_completed=0, note="time limit hit during coordinate screening")
            cm, cs = sc
        clean_sub = C.ade_fde(base, tr.X[sub_idx], tr.A[sub_idx], tr.Y[sub_idx], tr.valid[sub_idx], rs)[0]
        err_cap = 3.0 * max(clean_sub, 1e-3)

        # ---- game iterations: counted only when ACM finished AND the defender's retraining epoch finished
        last_dur = max([l.get("iter_s", 0.0) for l in log], default=0.0)
        while len(log) < a.game_iters:
            it = len(log) + 1
            if last_dur and time.time() + last_dur > vdl:
                break                                       # would not finish: do not start
            ti = time.time()
            with stg("game_acm"):
                am_n, as_n, pay, err, intr = ADV.acm(a_m, a_s, gs_sa, game, rs, a.cost_C, err_cap, a.sa_maxiter, cm, cs, deadline=vdl)
            if intr:
                print(f"[{var}] ACM interrupted in iteration {it}; iteration NOT counted"); break
            new_adv = gs_tr.gen_X(am_n, as_n).cpu()
            n = len(adv_sets) + 1
            cand, tinfo = C.snapshot(game), {}
            with stg("game_retrain"):
                C.train(cand, cat(tr.X, *adv_sets, new_adv), cat(*([tr.A] * (n + 1))), cat(*([tr.Y] * (n + 1))),
                        cat(*([tr.valid] * (n + 1))), 1, a.batch, a.lr, tag=f"{ds}/{var}/game{it}", deadline=vdl, info=tinfo)
            if tinfo["interrupted"] or tinfo["epochs_completed"] < 1:
                print(f"[{var}] defender retraining interrupted in iteration {it}; iteration NOT counted"); break
            a_m, a_s, game = am_n, as_n, cand
            adv_sets.append(new_adv)
            last_dur = time.time() - ti
            log.append({"iter": it, "payoff": pay, "ade_gen_on_sa_subset": err, "cost": ADV.cost(a_m, a_s), "iter_s": last_dur})
            print(f"[{var}] iteration {it}/{a.game_iters} COMPLETE: payoff={pay:.4f} ADE_gen={err:.3f} cost={log[-1]['cost']:.3f}", flush=True)
            tsave({"fingerprint": fp, "variant": var, "a_m": a_m, "a_s": a_s, "log": log, "adv_sets": adv_sets,
                   "cm": cm, "cs": cs, "game_state": game.state_dict(), "sec_state": None, "secure_epochs_completed": 0}, gck)
        done = len(log)
        common = dict(game_iterations_completed=done, game_log=log, vae_epochs_completed=vinfo["epochs_completed"])
        if done < a.game_iters:
            note = "ZERO game iterations completed: no result" if done == 0 else None
            return result_base(var, add_times(prev.get("stage_times_s"), st), "time_capped", "game", note=note, **common)

        # ---- secure model: original weights retrained on clean + all generated sets; must finish all epochs
        sec = C.snapshot(base)
        if state and state.get("sec_state") is not None:
            sec.load_state_dict(state["sec_state"]); sec.eval(); sec_done = state["secure_epochs_completed"]
        else:
            sinfo, n = {}, len(adv_sets)
            with stg("secure_train"):
                C.train(sec, cat(tr.X, *adv_sets), cat(*([tr.A] * (n + 1))), cat(*([tr.Y] * (n + 1))), cat(*([tr.valid] * (n + 1))),
                        a.secure_epochs, a.batch, a.lr, tag=f"{ds}/{var}/secure", deadline=vdl, info=sinfo)
            sec_done = sinfo["epochs_completed"]
            if sinfo["interrupted"] or sec_done < a.secure_epochs:
                return result_base(var, add_times(prev.get("stage_times_s"), st), "time_capped", "secure",
                                   secure_epochs_completed=sec_done, **common)
            ck = torch.load(gck, map_location="cpu"); ck["sec_state"] = sec.state_dict(); ck["secure_epochs_completed"] = sec_done
            tsave(ck, gck)
        common["secure_epochs_completed"] = sec_done

        # ---- evaluation + RTD: start only if the estimated cost fits before the HARD deadline
        est = t_E * (10 + 3 * a.n_random) * 1.3 + (0 if a.no_rtd else t_rtd_per_win * te.N * 4 * 1.3)
        if time.time() + est > hard_deadline:
            return result_base(var, add_times(prev.get("stage_times_s"), st), "time_capped", "evaluation",
                               note=f"estimated evaluation+RTD cost {est:.0f}s does not fit in the remaining budget", **common)
        with stg("evaluation"):
            Xadv = gs_te.gen_X(a_m, a_s).cpu()
            models = {"original": base, "game": game, "secure": sec, "cv": "cv"}
            raw = {"a_m": a_m.numpy(), "a_s": a_s.numpy(), "valid_index": te.valid.nonzero().numpy()}
            R = result_base(var, None, "complete", None, cost_l2=ADV.cost(a_m, a_s), nnz_a_m=int((a_m != 0).sum()),
                            nnz_a_s=int((a_s != 0).sum()), action_dim=dim, **common)
            for mn, m in models.items():
                ec = e_base_clean if mn == "original" else (e_cv_clean if mn == "cv" else E(m, te.X))
                ea = E(m, Xadv)
                raw[f"{mn}_clean_ade"], raw[f"{mn}_clean_fde"] = ec
                raw[f"{mn}_adv_ade"], raw[f"{mn}_adv_fde"] = ea
                R[mn] = {"clean": sm(ec), "adv": sm(ea), "combined": {k_: 0.5 * (sm(ec)[k_] + sm(ea)[k_]) for k_ in ("ade", "fde")}}
            rc = {n_: {"ade": [], "fde": []} for n_ in ("original", "game", "secure")}
            for r in range(a.n_random):                      # random attack: same L2 norm and same support as optimised
                g = torch.Generator().manual_seed(seed * 7919 + vi * 131 + r)
                Xr = gs_te.gen_X(rand_like(a_m, g), rand_like(a_s, g)).cpu()
                for mn in rc:
                    ar, fr = E(models[mn], Xr)
                    rc[mn]["ade"].append(float(ar.mean())); rc[mn]["fde"].append(float(fr.mean()))
            R["random_control"] = {"n": a.n_random}
            for mn, d in rc.items():
                R["random_control"][mn] = {"ade_mean": float(np.mean(d["ade"])), "ade_std": float(np.std(d["ade"])),
                                           "fde_mean": float(np.mean(d["fde"])), "fde_std": float(np.std(d["fde"]))}
                raw[f"rand_{mn}_ade_draws"], raw[f"rand_{mn}_fde_draws"] = np.array(d["ade"]), np.array(d["fde"])
            R["attack_gain_over_random_ade"] = R["original"]["adv"]["ade"] - R["random_control"]["original"]["ade_mean"]
        if not a.no_rtd:
            with stg("rtd"):
                d_clean, d_adv = te.d_obs, gs_te.gen_dobs(a_m, a_s).cpu()
                sc_c, _ = ADV.rtd_scores(d_clean, te.valid, 3); sc_a, _ = ADV.rtd_scores(d_adv, te.valid, 3)
                vm = te.valid.numpy()
                pur_adv, _, _ = ADV.rtd_purify(d_adv, te.valid, 3, rtd_thr)
                pur_clean, _, _ = ADV.rtd_purify(d_clean, te.valid, 3, rtd_thr)
                R["rtd"] = {"auroc_agent": ADV.auroc(sc_a[vm], sc_c[vm]), "thr": rtd_thr,
                            "flag_rate_clean": float((sc_c[vm] > rtd_thr).mean()), "flag_rate_adv": float((sc_a[vm] > rtd_thr).mean()),
                            "original_on_purified_adv": sm(E(base, te.build_X(pur_adv))),
                            "original_on_purified_clean": sm(E(base, te.build_X(pur_clean))),
                            "secure_on_purified_adv": sm(E(sec, te.build_X(pur_adv)))}
                raw["rtd_scores_clean"], raw["rtd_scores_adv"] = sc_c[vm], sc_a[vm]
        R["stage_times_s"] = add_times(prev.get("stage_times_s"), st)
        R["t_variant_s"] = time.time() - tv
        np.savez_compressed(os.path.join(a.out, "raw", f"{ds}_seed{seed}_{var}{tag}.npz"), **raw)
        if os.path.exists(gck):
            os.remove(gck)                                   # variant complete: game checkpoint no longer needed
        print(f"[{var}] COMPLETE orig adv={R['original']['adv']['ade']:.3f} random={R['random_control']['original']['ade_mean']:.3f} "
              f"secure adv={R['secure']['adv']['ade']:.3f} CV adv={R['cv']['adv']['ade']:.3f}", flush=True)
        del gs_sa, gs_tr, gs_te; torch.cuda.empty_cache()
        return R

    for var in a.variants:
        if res["variants"].get(var, {}).get("status") == "complete":
            continue
        remaining = [v for v in a.variants if res["variants"].get(v, {}).get("status") != "complete"]
        left_unit = min(unit_deadline, hard_deadline) - time.time()
        if left_unit < 60:
            for v in remaining:
                res["variants"].setdefault(v, result_base(v, {}, "not_started", "budget", game_iterations_completed=0))
            print(f"[{ds}/{seed}] unit budget exhausted; not started: {remaining}")
            break
        vdl = min(hard_deadline, time.time() + min(a.max_minutes_per_variant * 60, left_unit / len(remaining)))
        res["variants"][var] = run_variant(var, vdl)
        save_partial()
        if res["variants"][var]["status"] != "complete":
            R = res["variants"][var]
            print(f"[TIME-CAPPED] {ds}/{seed}/{var}: stopped at '{R['stopped_at']}', game iterations "
                  f"{R.get('game_iterations_completed', 0)}/{a.game_iters}. Not reported; resumable.", flush=True)

    res["t_unit_s"] = time.time() - t_unit
    complete = res["baseline"]["status"] == "complete" and all(res["variants"].get(v, {}).get("status") == "complete" for v in a.variants)
    res["complete"] = complete
    res["status"] = "complete" if complete else "incomplete"
    res["stage_times_s"] = add_times(res.pop("stage_times_prev", {}), stage_t)
    if complete:
        jdump(res, final)
        if os.path.exists(part):
            os.remove(part)
    else:
        jdump(res, part)
        print(f"[INCOMPLETE] {ds} seed {seed}: kept in {part}; not a finished experiment.", flush=True)
    return complete


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["apolloscape", "highd"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--out", default="results")
    ap.add_argument("--variants", nargs="+", default=["dense", "sparse", "cdl_sparse"])
    ap.add_argument("--limit", type=int, default=0, help="use only first N train windows (N//4 test); validation only")
    ap.add_argument("--smoke", action="store_true", help="1 epoch, 1 game iter, tiny SA; outputs tagged _SMOKE")
    ap.add_argument("--max_minutes_per_variant", type=float, default=12.0)
    ap.add_argument("--no_rtd", action="store_true")
    ap.add_argument("--force", action="store_true", help="recompute finished units")
    for k, v in DEFAULTS.items():
        ap.add_argument(f"--{k}", type=type(v), default=v)
    a = ap.parse_args()
    if a.smoke:
        a.base_epochs, a.game_iters, a.sa_maxiter, a.secure_epochs, a.vae_epochs, a.n_random = 1, 1, 2, 1, 2, 2
    os.makedirs(a.out, exist_ok=True)
    if not torch.cuda.is_available():
        sys.exit("CUDA required: Driving_Code's Seq2Seq hard-codes .cuda().")
    if a.game_iters < 1 or a.base_epochs < 1 or a.secure_epochs < 1:
        sys.exit("game_iters, base_epochs and secure_epochs must be >= 1")

    t_start = time.time()
    hard_deadline = t_start + a.budget_minutes * 60 - 45          # 45 s reserved for final writes
    left = lambda: hard_deadline - time.time()
    todo = []
    for s in a.seeds:
        for d in a.datasets:
            fin = os.path.join(a.out, f"{d}_seed{s}{'_SMOKE' if a.smoke else ''}.json")
            if os.path.exists(fin) and not a.force:
                print(f"[skip] {fin} already complete"); continue
            todo.append((s, d))
    summary = {"budget_minutes": a.budget_minutes, "started": env_info()["time"], "env": env_info(), "args": vars(a),
               "units": {}}
    for ui, (s, d) in enumerate(todo):
        name = f"{d}_seed{s}"
        if left() < 120:
            for ss, dd in todo[ui:]:
                summary["units"][f"{dd}_seed{ss}"] = "not_started_budget"
            print(f"[budget] {left():.0f}s left; stopping. Not started: {[f'{dd}_seed{ss}' for ss, dd in todo[ui:]]}"); break
        ud = time.time() + 0.93 * left() / (len(todo) - ui)
        ok = run_unit(a, d, s, min(ud, hard_deadline), hard_deadline)
        summary["units"][name] = "complete" if ok else "incomplete"
    elapsed = (time.time() - t_start) / 60
    summary.update(elapsed_min=elapsed, budget_exceeded=elapsed > a.budget_minutes,
                   overshoot_min=max(0.0, elapsed - a.budget_minutes),
                   note="The budget is enforced at batch/candidate granularity; non-interruptible operations can overshoot.")
    jdump(summary, os.path.join(a.out, "RUN_SUMMARY.json"))
    print(f"[end] elapsed {elapsed:.1f} min (budget {a.budget_minutes}); units: {summary['units']}")


if __name__ == "__main__":
    main()
