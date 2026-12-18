"""
Step 2 - Train and evaluate: accuracy AND explanation reliability under real hospital heterogeneity.

Methods:  central | local | fedavg | fedprox | fedbn
Outputs:  <out>/<method>_seed<k>.json  (per-client test metrics with 95% CI, cross-client matrix,
                                        Grad-CAM localisation / faithfulness / consistency)
          <out>/<method>_seed<k>_cams.npz (CAMs for figures)

Example (Kaggle/Colab GPU):
  for s in 0 1 2; do for m in central local fedavg fedprox fedbn; do
     python fedxai.py --csv data/data.csv --method $m --seed $s --out results; done; done
Leave-one-hospital-out:  add  --holdout nih
"""
import argparse, copy, glob, itertools, json, os, random, time
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F, torchvision
from PIL import Image
from sklearn.metrics import roc_auc_score, f1_score, balanced_accuracy_score
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms as T

MEAN, STD, S = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225], 224


# ---------------------------------------------------------------- data
def tfm(train):
    if train:
        return T.Compose([T.Grayscale(3), T.RandomResizedCrop(S, scale=(0.85, 1), ratio=(0.9, 1.1)),
                          T.RandomRotation(7), T.ToTensor(), T.Normalize(MEAN, STD)])
    return T.Compose([T.Grayscale(3), T.Resize((S, S)), T.ToTensor(), T.Normalize(MEAN, STD)])


class CXR(Dataset):
    def __init__(s, df, train): s.df, s.t = df.reset_index(drop=True), tfm(train)
    def __len__(s): return len(s.df)
    def __getitem__(s, i):
        r = s.df.iloc[i]
        return s.t(Image.open(r.path)), torch.tensor(float(r.label))


def loader(df, train, bs, workers):
    ds = CXR(df, train)
    if train:  # class-balanced sampling inside each hospital (no pre-balanced copies)
        w = df.label.map(1.0 / df.label.value_counts()).values
        sm = WeightedRandomSampler(torch.tensor(w, dtype=torch.double), len(df), replacement=True)
        return DataLoader(ds, bs, sampler=sm, num_workers=workers, drop_last=len(df) > bs)
    return DataLoader(ds, bs, shuffle=False, num_workers=workers)


# ---------------------------------------------------------------- model
def make_model(pretrained=True):
    m = torchvision.models.densenet121(weights=None)
    if pretrained:
        try:  # needs internet (Kaggle: Settings -> Internet on)
            m = torchvision.models.densenet121(weights="IMAGENET1K_V1")
        except Exception as e:
            local = glob.glob("/kaggle/input/**/densenet121*.pth", recursive=True)
            if not local:
                raise SystemExit(f"Could not download ImageNet weights ({type(e).__name__}). Turn Internet on, "
                                 "or attach a dataset containing densenet121-*.pth.")
            m.load_state_dict(torch.load(local[0], map_location="cpu"))
    m.classifier = nn.Linear(m.classifier.in_features, 1)
    return m


def bn_keys(model):
    return {f"{n}.{k}" for n, mod in model.named_modules() if isinstance(mod, nn.BatchNorm2d)
            for k in mod.state_dict()}


def train_epochs(model, dl, epochs, lr, mu, dev, amp):
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    anchor = [p.detach().clone() for p in model.parameters()] if mu > 0 else None
    for _ in range(epochs):
        for x, y in dl:
            x, y = x.to(dev, non_blocking=True), y.to(dev)
            with torch.autocast("cuda", enabled=amp):
                loss = F.binary_cross_entropy_with_logits(model(x).squeeze(1), y)
            if mu > 0:  # FedProx proximal term
                loss = loss + mu / 2 * sum(((p - a) ** 2).sum() for p, a in zip(model.parameters(), anchor))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()


@torch.no_grad()
def predict(model, df, a, dev):
    model.eval(); out = []
    for x, _ in loader(df, False, a.bs, a.workers):
        out.append(torch.sigmoid(model(x.to(dev)).squeeze(1).float()).cpu())
    return torch.cat(out).numpy()


def metrics(y, p, n_boot=1000, seed=0):
    two = len(set(y)) == 2
    r = dict(auc=roc_auc_score(y, p) if two else float("nan"), f1=f1_score(y, p > 0.5, zero_division=0),
             bacc=balanced_accuracy_score(y, p > 0.5), n=len(y))
    rng, aucs = np.random.default_rng(seed), []
    for _ in range(n_boot if two else 0):
        i = rng.integers(0, len(y), len(y))
        if len(set(y[i])) == 2:
            aucs.append(roc_auc_score(y[i], p[i]))
    r["auc_ci"] = [float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))] if aucs else [None, None]
    return {k: (float(v) if not isinstance(v, list) else v) for k, v in r.items()}


# ---------------------------------------------------------------- training regimes
def sub(df, c, split): return df[(df.client == c) & (df.split == split)]


def val_score(states, df, clients, a, dev, work):
    sc = []
    for c in clients:
        work.load_state_dict(states[c]); v = sub(df, c, "val")
        if v.label.nunique() == 2:
            sc.append(roc_auc_score(v.label.values, predict(work, v, a, dev)))
    return float(np.mean(sc)) if sc else 0.0


def run(df, clients, a, dev):
    """Returns {client: state_dict} = the model each hospital would deploy, plus a 'global' state."""
    work = make_model(not a.no_pretrained).to(dev)
    init = copy.deepcopy(work.state_dict())
    dls = {c: loader(sub(df, c, "train"), True, a.bs, a.workers) for c in clients}
    n = {c: len(sub(df, c, "train")) for c in clients}
    total_epochs = a.rounds * a.local_epochs
    best, best_states, log = -1, None, []

    if a.method == "central":
        pooled = loader(df[df.client.isin(clients) & (df.split == "train")], True, a.bs, a.workers)
        for e in range(total_epochs):
            train_epochs(work, pooled, 1, a.lr, 0, dev, a.amp)
            st = copy.deepcopy(work.state_dict()); states = {c: st for c in clients}
            v = val_score(states, df, clients, a, dev, work); log.append(v)
            if best_states is None or v > best: best, best_states = v, {**states, "global": st}
            work.load_state_dict(st)
        return best_states, log

    if a.method == "local":
        out = {}
        for c in clients:
            work.load_state_dict(init); b = -1
            for e in range(total_epochs):
                train_epochs(work, dls[c], 1, a.lr, 0, dev, a.amp)
                v = val_score({c: work.state_dict()}, df, [c], a, dev, work)
                if c not in out or v > b: b, out[c] = v, copy.deepcopy(work.state_dict())
            log.append(b)
        return out, log

    # federated: fedavg | fedprox | fedbn
    bnk = bn_keys(work); glob = copy.deepcopy(init)
    local_bn = {c: {k: init[k].clone() for k in bnk} for c in clients}
    for r in range(a.rounds):
        new = {}
        for c in clients:
            st = copy.deepcopy(glob)
            if a.method == "fedbn":
                st.update(local_bn[c])
            work.load_state_dict(st)
            train_epochs(work, dls[c], a.local_epochs, a.lr, a.mu if a.method == "fedprox" else 0, dev, a.amp)
            new[c] = {k: v.detach().clone() for k, v in work.state_dict().items()}
            if a.method == "fedbn":
                local_bn[c] = {k: new[c][k] for k in bnk}
        tot = sum(n.values())
        for k in glob:  # sample-size-weighted FedAvg aggregation
            if glob[k].dtype in (torch.int64, torch.long):
                glob[k] = new[clients[0]][k]
            else:
                glob[k] = sum(new[c][k].float() * (n[c] / tot) for c in clients).to(glob[k].dtype)
        states = {c: ({**glob, **local_bn[c]} if a.method == "fedbn" else glob) for c in clients}
        v = val_score(states, df, clients, a, dev, work); log.append(v)
        print(f"round {r + 1}/{a.rounds}  mean val AUC {v:.4f}", flush=True)
        if best_states is None or v > best:
            best, best_states = v, {**copy.deepcopy(states), "global": copy.deepcopy(glob)}
    return best_states, log


# ---------------------------------------------------------------- explainability
class GradCAM:
    """Grad-CAM on DenseNet's last dense block (hooked before the in-place ReLU)."""
    def __init__(s, model):
        s.m, s.act = model, None
        s.h = model.features.denseblock4.register_forward_hook(s._hook)
    def _hook(s, mod, inp, out):
        s.act = out
        if out.requires_grad:  # skip during no-grad passes (e.g. deletion/insertion)
            out.register_hook(lambda g: setattr(s, "grad", g))
    def __call__(s, x):
        s.m.eval(); s.m.zero_grad()
        with torch.enable_grad():
            logit = s.m(x).squeeze(1); logit.sum().backward()
        w = s.grad.mean((2, 3), keepdim=True)
        cam = F.relu((w * s.act).sum(1, keepdim=True))
        cam = F.interpolate(cam, (S, S), mode="bilinear", align_corners=False).squeeze(1)
        cam = cam / (cam.flatten(1).max(1)[0].view(-1, 1, 1) + 1e-8)
        return cam.detach(), torch.sigmoid(logit).detach()
    def close(s): s.h.remove()


def box_mask(boxes, orig_w):
    m, sc = np.zeros((S, S), bool), S / orig_w
    for b in boxes.split(";"):
        x, y, w, h = [float(v) * sc for v in b.split(",")]
        m[int(y):int(np.ceil(y + h)), int(x):int(np.ceil(x + w))] = True
    return m


@torch.no_grad()
def deletion_insertion(model, x, cam, steps=20):
    """AUC of P(pneumonia) as the most-important pixels are deleted (lower=more faithful)
    or inserted into a blurred image (higher=more faithful)."""
    order = torch.argsort(cam.flatten(), descending=True)
    n = order.numel(); blur = torchvision.transforms.functional.gaussian_blur(x, 31, 10.0)
    dels, ins = [], []
    for i in range(steps + 1):
        mk = torch.zeros(n, device=x.device); mk[order[: i * n // steps]] = 1; mk = mk.view(1, 1, S, S)
        dels.append(x * (1 - mk)); ins.append(blur * (1 - mk) + x * mk)
    pd_ = torch.sigmoid(model(torch.cat(dels)).squeeze(1)).cpu().numpy()
    pi = torch.sigmoid(model(torch.cat(ins)).squeeze(1)).cpu().numpy()
    trap = getattr(np, "trapezoid", None) or np.trapz
    return float(trap(pd_, dx=1 / steps)), float(trap(pi, dx=1 / steps))


def xai_eval(states, clients, df, a, dev):
    """Localisation + faithfulness on test pneumonia images with radiologist boxes, for every hospital's model,
    and consistency of explanations across hospitals' models."""
    xdf = df[(df.split == "test") & (df.boxes.fillna("") != "")].head(a.xai_n)  # every test image with boxes
    if len(xdf) == 0:
        return {}, {}
    xs = torch.stack([tfm(False)(Image.open(p)) for p in xdf.path])
    masks = [box_mask(b, w) for b, w in zip(xdf.boxes, xdf.orig_w)]
    model = make_model(False).to(dev); res, cams = {}, {}
    for c in list(dict.fromkeys(clients + ["global"])):
        if c not in states:
            continue
        model.load_state_dict(states[c]); gc = GradCAM(model); cl = []
        pg, iou, energy, dele, inse = [], [], [], [], []
        for i in range(len(xdf)):
            x = xs[i:i + 1].to(dev); cam, _ = gc(x); cm = cam[0].cpu().numpy(); cl.append(cm)
            m = masks[i]
            pg.append(m.flat[cm.argmax()])
            hot = cm >= np.quantile(cm, 0.8)
            iou.append((hot & m).sum() / ((hot | m).sum() + 1e-8))
            energy.append(cm[m].sum() / (cm.sum() + 1e-8))
            if i < a.faith_n:
                d, ins = deletion_insertion(model, x, cam[0]); dele.append(d); inse.append(ins)
        gc.close(); cams[c] = np.stack(cl).astype(np.float16)
        res[c] = dict(pointing_game=float(np.mean(pg)), iou_top20=float(np.mean(iou)),
                      energy_in_box=float(np.mean(energy)), deletion_auc=float(np.mean(dele)),
                      insertion_auc=float(np.mean(inse)), n=len(xdf))
    # cross-hospital explanation consistency: mean Pearson r between CAMs of different hospitals' models
    cs = [c for c in clients if c in cams]
    pairs = {}
    for c1, c2 in itertools.combinations(cs, 2):
        r = [np.corrcoef(cams[c1][i].ravel().astype(np.float32), cams[c2][i].ravel().astype(np.float32))[0, 1]
             for i in range(len(xdf))]
        pairs[f"{c1}|{c2}"] = float(np.nanmean(r))
    res["consistency_pairwise_r"] = pairs
    res["consistency_mean_r"] = float(np.mean(list(pairs.values()))) if pairs else None
    return res, cams


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True); ap.add_argument("--out", default="results")
    ap.add_argument("--method", required=True, choices=["central", "local", "fedavg", "fedprox", "fedbn"])
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--rounds", type=int, default=15)
    ap.add_argument("--local_epochs", type=int, default=1); ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--mu", type=float, default=0.01); ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--workers", type=int, default=2); ap.add_argument("--holdout", default=None)
    ap.add_argument("--xai_n", type=int, default=200); ap.add_argument("--faith_n", type=int, default=100)
    ap.add_argument("--no_pretrained", action="store_true")
    a = ap.parse_args()
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"; a.amp = dev == "cuda"
    df = pd.read_csv(a.csv, keep_default_na=False)
    clients = sorted(c for c in df.client.unique() if c != a.holdout)
    t0 = time.time()
    states, log = run(df, clients, a, dev)
    states_for_eval = states

    # test: each hospital's own model on its own test set + full cross-hospital matrix
    model = make_model(False).to(dev); own, cross = {}, {}
    all_clients = sorted(df.client.unique())
    for c in [k for k in states_for_eval]:
        model.load_state_dict(states_for_eval[c]); cross[c] = {}
        for t in all_clients:
            te = sub(df, t, "test"); p = predict(model, te, a, dev)
            cross[c][t] = metrics(te.label.values, p, seed=a.seed)
        if c in all_clients:
            own[c] = cross[c][c]
    if a.holdout:  # unseen hospital: global model (or mean of local models' predictions)
        te = sub(df, a.holdout, "test")
        if "global" in states:
            model.load_state_dict(states["global"]); p = predict(model, te, a, dev)
        else:
            ps = []
            for c in clients:
                model.load_state_dict(states[c]); ps.append(predict(model, te, a, dev))
            p = np.mean(ps, 0)
        own[f"holdout_{a.holdout}"] = metrics(te.label.values, p, seed=a.seed)

    xai, cams = xai_eval(states_for_eval, clients, df, a, dev)
    os.makedirs(a.out, exist_ok=True)
    tag = f"{a.method}_seed{a.seed}" + (f"_holdout-{a.holdout}" if a.holdout else "")
    json.dump(dict(args=vars(a), val_log=log, own_test=own, cross_test=cross, xai=xai,
                   minutes=(time.time() - t0) / 60), open(os.path.join(a.out, tag + ".json"), "w"), indent=1)
    np.savez_compressed(os.path.join(a.out, tag + "_cams.npz"), **cams)
    print(json.dumps(dict(own_test={k: round(v["auc"], 4) for k, v in own.items()},
                          xai={k: v for k, v in xai.items() if k != "consistency_pairwise_r"}), indent=1))


if __name__ == "__main__":
    main()
