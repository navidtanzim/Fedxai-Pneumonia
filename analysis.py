"""
Step 4 - Paper analysis from the saved Grad-CAM maps (no retraining).

  python analysis.py --csv /content/data/data.csv --res RESULTS_FOLDER

Writes to RESULTS_FOLDER/analysis/:
  localisation_per_method.csv   pointing game, IoU, energy-in-box per method (deployed-at-NIH model), with
                                95% bootstrap CIs over images and two chance baselines
  localisation_tests.csv        paired per-image bootstrap tests vs the centralised model and vs the
                                centre-prior baseline (Holm-corrected p-values)
  faithfulness.csv              insertion - deletion (one score; removes the shared confidence offset)
  explanation_similarity.csv    mean per-image Pearson r between the Grad-CAMs of every pair of models
  fig1_accuracy_vs_localisation.png, fig2_explanation_similarity.png, fig3_gradcam_examples.png
"""
import argparse, glob, json, os, re, warnings
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image

S = 224
METHODS = ["central", "local", "fedavg", "fedprox", "fedbn"]
NAMES = {"central": "Centralised", "local": "Local only", "fedavg": "FedAvg", "fedprox": "FedProx", "fedbn": "FedBN"}
COLORS = {"central": "#6B6B6B", "local": "#E69F00", "fedavg": "#0072B2", "fedprox": "#009E73", "fedbn": "#CC79A7"}
HOSP = {"kermany": "Kermany", "nih": "NIH", "openi": "Open-i"}


def style():
    plt.rcParams.update({
        "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlelocation": "left", "legend.frameon": False, "savefig.dpi": 400, "savefig.bbox": "tight",
        "pdf.fonttype": 42, "xtick.direction": "out", "ytick.direction": "out"})


def letter(ax, s, dx=-0.16, dy=1.04):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")


# ---------------------------------------------------------------- inputs
def box_mask(boxes, orig_w):
    m, sc = np.zeros((S, S), bool), S / float(orig_w)
    for b in boxes.split(";"):
        x, y, w, h = [float(v) * sc for v in b.split(",")]
        m[int(y):int(np.ceil(y + h)), int(x):int(np.ceil(x + w))] = True
    return m


def load_runs(res):
    """{(method, seed): {"json": dict, "cams": {model_key: array[n, S, S]}}} for runs without a hold-out."""
    runs = {}
    for f in glob.glob(os.path.join(res, "*_seed*.json")):
        m = re.match(r"(\w+?)_seed(\d+)\.json$", os.path.basename(f))
        if not m or m.group(1) not in METHODS:
            continue
        npz = f[:-5] + "_cams.npz"
        if not os.path.exists(npz):
            continue
        z = np.load(npz)
        runs[(m.group(1), int(m.group(2)))] = dict(json=json.load(open(f)),
                                                    cams={k: z[k].astype(np.float32) for k in z.files})
    return runs


# ---------------------------------------------------------------- per-image metrics
def per_image(cams, masks):
    pg, iou, en = [], [], []
    for cm, m in zip(cams, masks):
        pg.append(float(m.flat[cm.argmax()]))
        hot = cm >= np.quantile(cm, 0.8)
        iou.append((hot & m).sum() / ((hot | m).sum() + 1e-8))
        en.append(cm[m].sum() / (cm.sum() + 1e-8))
    return dict(pointing_game=np.array(pg), iou_top20=np.array(iou), energy_in_box=np.array(en))


def chance_baselines(masks):
    """Uniform random map (analytic expectation) and a centred Gaussian 'centre prior' map."""
    area = np.array([m.mean() for m in masks])
    q = 0.2  # top-20% mask, as in fedxai.py
    uniform = dict(pointing_game=area, energy_in_box=area, iou_top20=q * area / (q + area - q * area))
    yy, xx = np.mgrid[0:S, 0:S]
    centre = np.exp(-(((xx - S / 2) ** 2 + (yy - S / 2) ** 2) / (2 * (0.25 * S) ** 2)))
    centre_prior = per_image([centre] * len(masks), masks)
    return uniform, centre_prior


def boot_ci(x, n_boot, rng):
    idx = rng.integers(0, len(x), (n_boot, len(x)))
    b = x[idx].mean(1)
    return np.percentile(b, 2.5), np.percentile(b, 97.5)


def paired_test(a, b, n_boot, rng):
    d = a - b
    idx = rng.integers(0, len(d), (n_boot, len(d)))
    bd = d[idx].mean(1)
    p = 2 * min((bd <= 0).mean(), (bd >= 0).mean())
    return d.mean(), np.percentile(bd, 2.5), np.percentile(bd, 97.5), min(1.0, max(p, 1 / n_boot))


def holm(p):
    p = np.asarray(p, float); order = np.argsort(p); out = np.empty_like(p); running = 0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i])); out[i] = running
    return out


def pearson_maps(a, b):
    a = a.reshape(len(a), -1); b = b.reshape(len(b), -1)
    a = a - a.mean(1, keepdims=True); b = b - b.mean(1, keepdims=True)
    den = np.sqrt((a ** 2).sum(1) * (b ** 2).sum(1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return (a * b).sum(1) / den


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True); ap.add_argument("--res", required=True)
    ap.add_argument("--out", default=None); ap.add_argument("--xai_n", type=int, default=200)
    ap.add_argument("--n_boot", type=int, default=10000); ap.add_argument("--target", default="nih")
    a = ap.parse_args()
    out = a.out or os.path.join(a.res, "analysis"); os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(0); style(); warnings.filterwarnings("ignore", category=RuntimeWarning)

    df = pd.read_csv(a.csv, keep_default_na=False)
    xdf = df[(df.split == "test") & (df.boxes != "")].head(a.xai_n).reset_index(drop=True)  # same order as fedxai.py
    masks = [box_mask(b, w) for b, w in zip(xdf.boxes, xdf.orig_w)]
    runs = load_runs(a.res)
    if not runs:
        raise SystemExit(f"No finished runs with saved Grad-CAMs in {a.res}")
    methods = [m for m in METHODS if any(k[0] == m for k in runs)]
    seeds = sorted({k[1] for k in runs})
    tgt = a.target  # the hospital whose radiologist boxes are scored; its deployed model is evaluated
    print(f"{len(xdf)} box-annotated test images ({tgt}); methods {methods}; seeds {seeds}")

    # ---- localisation, per image, averaged over seeds (model deployed at the target hospital)
    metric_names = ["pointing_game", "iou_top20", "energy_in_box"]
    per = {}
    for m in methods:
        vals = [per_image(runs[(m, s)]["cams"][tgt], masks) for s in seeds if (m, s) in runs]
        per[m] = {k: np.mean([v[k] for v in vals], 0) for k in metric_names}
        per[m]["_seed_means"] = {k: [float(v[k].mean()) for v in vals] for k in metric_names}
    uniform, centre_prior = chance_baselines(masks)

    rows = []
    for m in methods + ["chance_uniform", "chance_centre_prior"]:
        src = per[m] if m in per else (uniform if m == "chance_uniform" else centre_prior)
        r = dict(method=m)
        for k in metric_names:
            lo, hi = boot_ci(src[k], a.n_boot, rng)
            r[k] = src[k].mean(); r[k + "_ci_low"] = lo; r[k + "_ci_high"] = hi
            if m in per:
                r[k + "_seed_sd"] = float(np.std(per[m]["_seed_means"][k], ddof=1)) if len(seeds) > 1 else 0.0
        rows.append(r)
    loc = pd.DataFrame(rows); loc.to_csv(os.path.join(out, "localisation_per_method.csv"), index=False)

    tests = []
    for k in metric_names:
        for m in methods:
            if m != "central" and "central" in per:
                d, lo, hi, p = paired_test(per[m][k], per["central"][k], a.n_boot, rng)
                tests.append(dict(metric=k, comparison=f"{m} vs central", diff=d, ci_low=lo, ci_high=hi, p=p))
            d, lo, hi, p = paired_test(per[m][k], centre_prior[k], a.n_boot, rng)
            tests.append(dict(metric=k, comparison=f"{m} vs centre prior", diff=d, ci_low=lo, ci_high=hi, p=p))
    tests = pd.DataFrame(tests); tests["p_holm"] = holm(tests.p)
    tests.to_csv(os.path.join(out, "localisation_tests.csv"), index=False)

    # ---- faithfulness: insertion - deletion from the saved per-run means (target hospital's model)
    frows = []
    for (m, s), r in sorted(runs.items()):
        x = r["json"]["xai"].get(tgt, {})
        if "insertion_auc" in x:
            frows.append(dict(method=m, seed=s, insertion=x["insertion_auc"], deletion=x["deletion_auc"],
                              ins_minus_del=x["insertion_auc"] - x["deletion_auc"]))
    faith = pd.DataFrame(frows).groupby("method")[["insertion", "deletion", "ins_minus_del"]].agg(["mean", "std"])
    faith.to_csv(os.path.join(out, "faithfulness.csv"))

    # ---- accuracy at the target hospital, per seed
    acc = pd.DataFrame([dict(method=m, seed=s, auc=runs[(m, s)]["json"]["own_test"][tgt]["auc"])
                        for (m, s) in runs if tgt in runs[(m, s)]["json"]["own_test"]])

    # ---- explanation similarity between models (same images), averaged over images and seeds
    models = [("central", "nih", "Centralised")] + [(m, "nih", NAMES[m]) for m in ("fedavg", "fedprox")]
    for m in ("fedbn", "local"):
        models += [(m, h, f"{NAMES[m]} ({HOSP[h]})") for h in ("nih", "kermany", "openi")]
    models = [x for x in models if any((x[0], s) in runs and x[1] in runs[(x[0], s)]["cams"] for s in seeds)]
    n = len(models); sim = np.full((n, n), np.nan)
    for i in range(n):
        for j in range(n):
            rs = []
            for s in seeds:
                if (models[i][0], s) in runs and (models[j][0], s) in runs:
                    rs.append(np.nanmean(pearson_maps(runs[(models[i][0], s)]["cams"][models[i][1]],
                                                      runs[(models[j][0], s)]["cams"][models[j][1]])))
            sim[i, j] = np.mean(rs) if rs else np.nan
    labels = [x[2] for x in models]
    pd.DataFrame(sim, index=labels, columns=labels).to_csv(os.path.join(out, "explanation_similarity.csv"))

    # ================================================================ figures
    nimg, nseed = len(xdf), len(seeds)
    # ---- Figure 1: accuracy is matched, localisation is not
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw=dict(wspace=0.38))
    xs = np.arange(len(methods)); jit = np.linspace(-0.12, 0.12, max(nseed, 1))
    for i, m in enumerate(methods):
        v = acc[acc.method == m].sort_values("seed").auc.values
        a1.scatter(i + jit[:len(v)], v, s=14, color=COLORS[m], alpha=0.6, lw=0, zorder=2)
        a1.plot([i - 0.22, i + 0.22], [v.mean()] * 2, color=COLORS[m], lw=2, zorder=3)
    a1.set_xticks(xs, [NAMES[m] for m in methods], rotation=30, ha="right")
    a1.set_ylabel(f"AUC at {HOSP.get(tgt, tgt)} (test set)")
    a1.set_title(f"Diagnostic accuracy at {HOSP.get(tgt, tgt)}")
    a1.margins(x=0.08, y=0.15); letter(a1, "a")

    k = "pointing_game"
    for i, m in enumerate(methods):
        r = loc[loc.method == m].iloc[0]
        a2.errorbar(i, r[k], yerr=[[r[k] - r[k + "_ci_low"]], [r[k + "_ci_high"] - r[k]]], fmt="o",
                    color=COLORS[m], ms=5, capsize=2, lw=1.2, zorder=3)
        sm = per[m]["_seed_means"][k]
        a2.scatter(i + 0.22 + jit[:len(sm)] * 0.5, sm, s=9, color=COLORS[m], alpha=0.5, lw=0, zorder=2)
    from matplotlib.lines import Line2D
    handles = []
    for name, val, ls in [("Centre-prior map", loc.loc[loc.method == "chance_centre_prior", k].iloc[0], "--"),
                          ("Random map", loc.loc[loc.method == "chance_uniform", k].iloc[0], ":")]:
        a2.axhline(val, color="#6B6B6B", ls=ls, lw=1, zorder=1)
        handles.append(Line2D([], [], color="#6B6B6B", ls=ls, lw=1, label=name))
    a2.legend(handles=handles, loc="upper left", handlelength=2.2, title="Chance level", title_fontsize=7,
              alignment="left")
    a2.set_xticks(xs, [NAMES[m] for m in methods], rotation=30, ha="right")
    a2.set_ylabel("Pointing game (hit rate)")
    a2.set_title("Grad-CAM peak inside the radiologist box")
    a2.set_ylim(0, max(0.7, loc[k + "_ci_high"].max() * 1.4)); a2.set_xlim(-0.5, len(methods) - 0.4)
    letter(a2, "b")
    fig.savefig(os.path.join(out, "fig1_accuracy_vs_localisation.png")); figs = {"fig1": fig}

    # ---- Figure 2: explanation similarity between models
    fig2, ax = plt.subplots(figsize=(5.2, 4.6))
    im = ax.imshow(sim, cmap="viridis", vmin=0, vmax=1)
    for i in range(n):
        for j in range(n):
            if not np.isnan(sim[i, j]):
                ax.text(j, i, f"{sim[i, j]:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if sim[i, j] < 0.6 else "black")
    ax.set_xticks(range(n), labels, rotation=45, ha="right"); ax.set_yticks(range(n), labels)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0)
    cb = fig2.colorbar(im, ax=ax, fraction=0.04, pad=0.03); cb.set_label("Heatmap similarity (Pearson r)")
    cb.set_ticks([0, 0.25, 0.5, 0.75, 1.0]); cb.outline.set_visible(False)
    ax.set_title("Similarity of Grad-CAM maps between models")
    fig2.savefig(os.path.join(out, "fig2_explanation_similarity.png")); figs["fig2"] = fig2

    # ---- Figure 3: example Grad-CAMs with the radiologist box
    show = [("central", "nih", "Centralised"), ("fedavg", "nih", "FedAvg"), ("fedprox", "nih", "FedProx"),
            ("fedbn", "nih", "FedBN (NIH)"), ("local", "nih", "Local (NIH)")]
    show = [x for x in show if (x[0], seeds[0]) in runs]
    pick = list(range(min(4, nimg)))
    fig3, axs = plt.subplots(len(pick), len(show) + 1, figsize=(7.2, 1.25 * len(pick) + 0.3),
                             gridspec_kw=dict(wspace=0.04, hspace=0.06), squeeze=False)
    for r, i in enumerate(pick):
        img = np.array(Image.open(xdf.path[i]).convert("L").resize((S, S)))
        for c in range(len(show) + 1):
            ax = axs[r, c]; ax.imshow(img, cmap="gray"); ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if c > 0:
                m, h, title = show[c - 1]
                ax.imshow(runs[(m, seeds[0])]["cams"][h][i], cmap="inferno", alpha=0.45, vmin=0, vmax=1)
                if r == 0:
                    ax.set_title(title, fontsize=8, loc="center")
            elif r == 0:
                ax.set_title("X-ray", fontsize=8, loc="center")
            ys, xs_ = np.where(masks[i])
            for b in xdf.boxes[i].split(";"):
                x, y, w, hh = [float(v) * S / float(xdf.orig_w[i]) for v in b.split(",")]
                ax.add_patch(Rectangle((x, y), w, hh, fill=False, ec="#56B4E9", lw=1.2))
    fig3.savefig(os.path.join(out, "fig3_gradcam_examples.png")); figs["fig3"] = fig3

    # ---- printed summary
    pd.set_option("display.width", 160)
    print("\nLocalisation (model deployed at", tgt, "; mean over images, 95% CI):")
    print(loc[["method"] + [c for c in loc.columns if c.startswith(tuple(metric_names)) and "seed" not in c]]
          .round(3).to_string(index=False))
    print("\nPaired per-image tests (Holm-corrected):"); print(tests.round(4).to_string(index=False))
    print("\nFaithfulness (insertion - deletion, mean and SD over seeds):"); print(faith.round(3).to_string())
    cap = (f"Figure 1. (a) Test AUC at {HOSP.get(tgt, tgt)} for the model each method deploys there; dots are "
           f"{nseed} training seeds, bars their mean. (b) Pointing game on {nimg} {HOSP.get(tgt, tgt)} test X-rays with "
           f"radiologist pneumonia boxes: large dot = mean over images (seeds averaged), whiskers = 95% bootstrap CI "
           f"over images, small dots = seed means; lines = chance level of a uniform random map and of a centred "
           f"Gaussian map.\n"
           f"Figure 2. Mean per-image Pearson correlation between Grad-CAM maps of two models on the same {nimg} "
           f"X-rays, averaged over {nseed} seeds. Labels in brackets name the hospital whose model is shown "
           f"(FedBN and local training give each hospital its own model).\n"
           f"Figure 3. Grad-CAM maps (seed {seeds[0]}) on four {HOSP.get(tgt, tgt)} test X-rays; blue boxes are the "
           f"radiologist pneumonia boxes.")
    open(os.path.join(out, "figure_captions.txt"), "w").write(cap)
    print("\nSaved to", out)
    return figs


if __name__ == "__main__":
    main()
