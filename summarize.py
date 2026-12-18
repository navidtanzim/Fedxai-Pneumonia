"""
Step 3 - Collect all runs into paper tables (mean ± SD over seeds).
  python summarize.py --res results
Writes results/table_accuracy.csv, results/table_xai.csv, results/table_agreement_with_central.csv
"""
import argparse, glob, json, os, re
import numpy as np, pandas as pd

ap = argparse.ArgumentParser(); ap.add_argument("--res", default="results"); a = ap.parse_args()
acc, xai = [], []
for f in glob.glob(os.path.join(a.res, "*_seed*.json")):
    r = json.load(open(f)); m = re.match(r"(\w+?)_seed(\d+)(?:_holdout-(\w+))?\.json", os.path.basename(f))
    method, seed, hold = m.group(1), int(m.group(2)), m.group(3) or "-"
    for c, v in r["own_test"].items():
        acc.append(dict(method=method, holdout=hold, seed=seed, client=c, auc=v["auc"], f1=v["f1"], bacc=v["bacc"]))
    for c, v in r["xai"].items():
        if isinstance(v, dict) and "pointing_game" in v:
            xai.append(dict(method=method, holdout=hold, seed=seed, model=c, **{k: v[k] for k in v if k != "n"}))
    if r["xai"].get("consistency_mean_r") is not None:
        xai.append(dict(method=method, holdout=hold, seed=seed, model="cross-hospital", consistency_r=r["xai"]["consistency_mean_r"]))

if not acc:
    raise SystemExit(f"No finished runs in {a.res} yet: train first (and check that data preparation worked).")
fmt = lambda s: f"{s.mean():.3f} ± {s.std(ddof=1) if len(s) > 1 else 0:.3f}"
A = pd.DataFrame(acc).groupby(["holdout", "method", "client"])[["auc", "f1", "bacc"]].agg(fmt)
X = pd.DataFrame(xai).drop(columns="seed").groupby(["holdout", "method", "model"]).agg(lambda s: fmt(s.dropna()) if s.notna().any() else "")
A.to_csv(os.path.join(a.res, "table_accuracy.csv")); X.to_csv(os.path.join(a.res, "table_xai.csv"))
print(A.to_string(), "\n\n", X.to_string())

# Agreement of each method's explanations with the centralised model (same seed, same images)
rows = []
for f in glob.glob(os.path.join(a.res, "*_seed*_cams.npz")):
    name = os.path.basename(f)
    if name.startswith("central_") or "holdout" in name:
        continue
    seed = re.search(r"seed(\d+)", name).group(1)
    cf = os.path.join(a.res, f"central_seed{seed}_cams.npz")
    if not os.path.exists(cf):
        continue
    ref = np.load(cf)["global"].astype(np.float32); cams = np.load(f)
    for k in cams.files:
        c = cams[k].astype(np.float32)
        r = [np.corrcoef(c[i].ravel(), ref[i].ravel())[0, 1] for i in range(len(c))]
        rows.append(dict(method=name.split("_seed")[0], seed=int(seed), model=k, r_vs_central=np.nanmean(r)))
if rows:
    G = pd.DataFrame(rows).groupby(["method", "model"])["r_vs_central"].agg(fmt)
    G.to_csv(os.path.join(a.res, "table_agreement_with_central.csv")); print("\n", G.to_string())
