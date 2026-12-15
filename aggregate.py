"""Aggregate results into CSV / LaTeX tables (mean +- std over seeds).

PRIMARY summary (summary.csv / summary.tex): only units whose result file is final (`complete` = baseline fully
trained AND every requested variant complete) and, within them, variants with status == 'complete'.
Incomplete / time-capped units and variants are NEVER mixed in; they are listed separately, without metrics,
in summary_incomplete.csv.  Smoke/validation outputs (*_SMOKE*) are ignored."""
import glob, json, os, sys
import numpy as np

root = sys.argv[1] if len(sys.argv) > 1 else "results"
files = [f for f in sorted(glob.glob(os.path.join(root, "*_seed*.json")))
         if "SMOKE" not in f and "partial" not in f and "config_" not in os.path.basename(f)]
if not files:
    print("no finished non-smoke result files found")
rows = {}
for f in files:
    r = json.load(open(f))
    if not (r.get("complete") is True and r.get("baseline", {}).get("status") == "complete"):
        print(f"[excluded] {f}: not a complete unit"); continue
    for v, R in r["variants"].items():
        if R.get("status") != "complete" or R.get("game_iterations_completed") != R.get("game_iterations_requested"):
            print(f"[excluded] {f}:{v}: status={R.get('status')}"); continue
        def g(*path):
            x = R
            for p in path:
                x = x.get(p) if isinstance(x, dict) else None
                if x is None: return np.nan
            return x
        rec = {"cv_clean_ADE": r["clean_test_cv"]["ade"], "cv_adv_ADE": g("cv", "adv", "ade"),
               "clean_ADE": r["clean_test_original"]["ade"], "clean_FDE": r["clean_test_original"]["fde"],
               "orig_adv_ADE": g("original", "adv", "ade"), "orig_adv_FDE": g("original", "adv", "fde"),
               "rand_orig_ADE": g("random_control", "original", "ade_mean"),
               "game_adv_ADE": g("game", "adv", "ade"),
               "sec_clean_ADE": g("secure", "clean", "ade"), "sec_adv_ADE": g("secure", "adv", "ade"),
               "sec_adv_FDE": g("secure", "adv", "fde"), "rand_sec_ADE": g("random_control", "secure", "ade_mean"),
               "gain_over_random": g("attack_gain_over_random_ade"), "cost": R["cost_l2"],
               "rtd_auroc": g("rtd", "auroc_agent"), "rtd_pur_adv_ADE": g("rtd", "original_on_purified_adv", "ade")}
        rows.setdefault((r["dataset"], v), []).append(rec)
if not rows:
    sys.exit("no complete units/variants to aggregate")
keys = list(next(iter(rows.values()))[0])
with open(os.path.join(root, "summary.csv"), "w") as fh:
    fh.write("dataset,variant,n_seeds," + ",".join(f"{k}_mean,{k}_std" for k in keys) + "\n")
    for (d, v), L in sorted(rows.items()):
        cells = []
        for k in keys:
            x = np.array([l[k] for l in L], float); cells += [f"{np.nanmean(x):.4f}", f"{np.nanstd(x):.4f}"]
        fh.write(f"{d},{v},{len(L)}," + ",".join(cells) + "\n")
with open(os.path.join(root, "summary.tex"), "w") as fh:
    fh.write("\\begin{tabular}{llrrrrrrr}\\toprule\nDataset & Adversary & CV ADE (clean/att.) & GRIP++ clean & GRIP++ attacked & Random ctrl & Secure attacked & $\\|a\\|_2$ & RTD AUROC\\\\\\midrule\n")
    for (d, v), L in sorted(rows.items()):
        m = lambda k: np.nanmean([l[k] for l in L]); s = lambda k: np.nanstd([l[k] for l in L])
        fh.write(f"{d} & {v.replace('_', chr(92) + '_')} & {m('cv_clean_ADE'):.2f}/{m('cv_adv_ADE'):.2f} & {m('clean_ADE'):.3f} & "
                 f"{m('orig_adv_ADE'):.3f}$\\pm${s('orig_adv_ADE'):.3f} & {m('rand_orig_ADE'):.3f} & "
                 f"{m('sec_adv_ADE'):.3f}$\\pm${s('sec_adv_ADE'):.3f} & {m('cost'):.2f} & {m('rtd_auroc'):.3f}\\\\\n")
    fh.write("\\bottomrule\\end{tabular}\n")
print("wrote summary.csv / summary.tex from", len(files), "unit file(s)")

# ---- incomplete / time-capped work, labelled separately, no metrics
inc = []
for f in sorted(glob.glob(os.path.join(root, "*_seed*.partial.json"))):
    if "SMOKE" in f:
        continue
    r = json.load(open(f))
    vs = r.get("variants", {})
    inc.append([r["dataset"], r["seed"], r.get("status"), r.get("baseline", {}).get("status"),
                f"{r.get('baseline', {}).get('epochs_completed')}/{r.get('baseline', {}).get('epochs_requested')}",
                ";".join(f"{k}:{v.get('status')}@{v.get('stopped_at')}:{v.get('game_iterations_completed')}/{v.get('game_iterations_requested')}it"
                         for k, v in vs.items())])
with open(os.path.join(root, "summary_incomplete.csv"), "w") as fh:
    fh.write("dataset,seed,unit_status,baseline_status,baseline_epochs,variants(status@stage:iterations)\n")
    for row in inc:
        fh.write(",".join(str(x) for x in row) + "\n")
print(f"{len(inc)} incomplete unit(s) listed in summary_incomplete.csv (NOT part of the primary summary)")
