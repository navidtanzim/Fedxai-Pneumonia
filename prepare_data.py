"""
Step 1 - Build the multi-hospital chest X-ray federation from open sources (no Kaggle account or token).

Each source = one "hospital" (client). Colab default (all from Hugging Face, no account, no competition data):
  --kermany_hf  Kermany pediatric set (mirror with original file names)
  --nih_hf      NIH ChestX-ray14 adults: Pneumonia vs No Finding + radiologist Pneumonia boxes (BBox_List_2017)
  --openi hf    Indiana University adults (Open-i)
Other supported sources:
  kermany : pediatric pneumonia, Guangzhou (Mendeley Data, CC BY 4.0)
            https://data.mendeley.com/datasets/rscbjbr9sj/2  -> ChestXRay2017.zip
  rsna    : adult NIH Clinical Center images with radiologist pneumonia boxes (RSNA 2018 challenge, rsna.org)
            images zip + annotations JSON (MD.ai export) from s3.amazonaws.com/east1.public.rsna.org
  openi   : adult, Indiana University hospital network (Open-i), Hugging Face "ykumards/open-i"
            positive = report MeSH/Problems mention pneumonia, consolidation, infiltrate, airspace disease
            or lung opacity; negative = "normal"

Output: <out>/images/<client>/*.png (256x256 grayscale) and <out>/data.csv with
columns: path, label, client, split, pid, boxes, orig_w
Splits are by PATIENT (no patient appears in two splits).

Usage:
  python prepare_data.py --kermany_hf /content/raw/kermany --nih_hf /content/raw/nih --openi hf \
                         --out /content/data --cap 4000
"""
import argparse, base64, glob, io, json, os, re, zipfile
from collections import Counter
import numpy as np, pandas as pd
from PIL import Image
from sklearn.model_selection import GroupShuffleSplit


# ---------------------------------------------------------------- helpers
def group_split(df, seed, test=0.2, val=0.1):
    df = df.reset_index(drop=True).copy()
    df["split"] = "train"
    gss = GroupShuffleSplit(n_splits=1, test_size=test, random_state=seed)
    _, te = next(gss.split(df, groups=df["pid"]))
    df.loc[te, "split"] = "test"
    tr = df[df.split == "train"]
    gss2 = GroupShuffleSplit(n_splits=1, test_size=val / (1 - test), random_state=seed)
    _, va = next(gss2.split(tr, groups=tr["pid"]))
    df.loc[tr.index[va], "split"] = "val"
    return df


def cap_patients(df, cap, seed):
    """Keep at most `cap` images by sampling whole patients (keeps the source's own class ratio)."""
    if cap is None or len(df) <= cap:
        return df
    pids = df["pid"].drop_duplicates().sample(frac=1, random_state=seed)
    boxed = set(df.loc[df.get("boxes", pd.Series("", index=df.index)).fillna("") != "", "pid"])
    pids = pd.concat([pids[pids.isin(boxed)], pids[~pids.isin(boxed)]])  # keep box-annotated patients
    counts = df.groupby("pid").size().loc[pids].cumsum()
    return df[df.pid.isin(counts[counts <= cap].index)]


def save_png(img, dst, size=256):
    img.convert("L").resize((size, size), Image.BILINEAR).save(dst)


def dicom_to_pil(raw):
    import pydicom
    a = pydicom.dcmread(io.BytesIO(raw)).pixel_array.astype(np.float32)
    a = (a - a.min()) / (a.max() - a.min() + 1e-6) * 255
    return Image.fromarray(a.astype(np.uint8))


# ---------------------------------------------------------------- kermany (folder with extracted ChestXRay2017.zip)
def kermany(root):
    # unpack any zip left inside the folder (the Mendeley archive can contain nested zips)
    for zp in glob.glob(os.path.join(root, "**", "*.zip"), recursive=True):
        print("unpacking", zp)
        zipfile.ZipFile(zp).extractall(os.path.dirname(zp)); os.remove(zp)
    rows = []
    for p in glob.glob(os.path.join(root, "**", "*"), recursive=True):
        if "__MACOSX" in p or not p.lower().endswith((".jpeg", ".jpg", ".png")):
            continue
        cls = os.path.basename(os.path.dirname(p)).upper()
        if cls not in ("NORMAL", "PNEUMONIA"):
            continue
        fn = os.path.basename(p)
        m = re.match(r"(person\d+)_", fn, re.I)
        pid = m.group(1).lower() if m else re.sub(r"-\d+\.(jpe?g|png)$", "", fn, flags=re.I)
        rows.append(dict(src=p, label=int(cls == "PNEUMONIA"), pid="k_" + pid, fn=fn, boxes="", orig_w=0))
    if not rows:
        found = sorted(glob.glob(os.path.join(root, "**", "*"), recursive=True))[:20]
        raise SystemExit(
            f"No Kermany images found under {root}. Expected .../NORMAL/*.jpeg and .../PNEUMONIA/*.jpeg.\n"
            f"First entries found: {found or 'NOTHING - the download or unzip failed'}")
    df = pd.DataFrame(rows).drop_duplicates(["fn", "label"]).drop(columns="fn")
    return df, lambda src: Image.open(src)


# ---------------------------------------------------------------- rsna (rsna.org zip of DICOMs + MD.ai annotation JSON)
def rsna(zip_path, json_path):
    import pydicom
    J = json.load(open(json_path))
    names = {l["id"]: l.get("name", "") for g in J.get("labelGroups", []) for l in g.get("labels", [])}
    anns = [a for d in J.get("datasets", []) for a in d.get("annotations", [])]
    print("RSNA annotation labels:", Counter(names.get(a.get("labelId"), "?") for a in anns).most_common())
    info = {}  # key: SOPInstanceUID or StudyInstanceUID -> {"names": set, "boxes": list}
    for a in anns:
        name = names.get(a.get("labelId"), "")
        d = a.get("data") or {}
        for key in {a.get("SOPInstanceUID"), a.get("StudyInstanceUID")} - {None}:
            e = info.setdefault(key, {"names": set(), "boxes": set()})
            e["names"].add(name)
            if "opacity" in name.lower() and all(k in d for k in ("x", "y", "width", "height")):
                e["boxes"].add(f"{d['x']},{d['y']},{d['width']},{d['height']}")
    z = zipfile.ZipFile(zip_path)
    rows = []
    for m in z.namelist():
        if m.endswith("/") or "__MACOSX" in m:
            continue
        try:
            h = pydicom.dcmread(io.BytesIO(z.read(m)), stop_before_pixels=True)
        except Exception:
            continue
        sop, study = str(getattr(h, "SOPInstanceUID", "")), str(getattr(h, "StudyInstanceUID", ""))
        nm, bx = set(), set()
        for key in (sop, study):
            if key in info:
                nm |= info[key]["names"]; bx |= info[key]["boxes"]
        if bx:
            label = 1
        elif any(n.lower() == "normal" for n in nm):
            label = 0
        else:
            continue  # "No Lung Opacity / Not Normal" or unannotated: excluded
        rows.append(dict(src=m, label=label, pid="r_" + str(getattr(h, "PatientID", "") or study),
                         boxes=";".join(sorted(bx)), orig_w=int(getattr(h, "Columns", 1024))))
    if not rows:
        raise SystemExit("RSNA: no images could be matched to annotations. Send the 'RSNA annotation labels' "
                         f"line above and these zip entries: {z.namelist()[:5]}")
    df = pd.DataFrame(rows)
    print(f"RSNA: {len(df)} usable images ({df.label.sum()} with opacity boxes)")
    return df, lambda src: dicom_to_pil(z.read(src))


# ---------------------------------------------------------------- open-i (Indiana University) from Hugging Face
OPENI_POS = re.compile(r"pneumonia|consolidation|infiltrat|airspace disease|opacity/lung", re.I)


def _img_bytes(v):
    if v is None:
        return None
    if isinstance(v, dict):
        v = v.get("bytes")
    if isinstance(v, str):
        try:
            return base64.b64decode(v)
        except Exception:
            return None
    if hasattr(v, "save"):  # already a PIL image
        b = io.BytesIO(); v.save(b, format="PNG"); return b.getvalue()
    return bytes(v)


def openi(raw_dir):
    from datasets import load_dataset
    ds = load_dataset("ykumards/open-i", split="train")
    os.makedirs(raw_dir, exist_ok=True)
    rows = []
    for r in ds:
        mesh = f"{r.get('MeSH') or ''};{r.get('Problems') or ''}"
        if OPENI_POS.search(mesh):
            label = 1
        elif (r.get("MeSH") or "").strip().lower() == "normal":
            label = 0
        else:
            continue
        b = _img_bytes(r.get("img_frontal"))
        if not b:
            continue
        dst = os.path.join(raw_dir, f"{r['uid']}.img")
        with open(dst, "wb") as f:
            f.write(b)
        rows.append(dict(src=dst, label=label, pid=f"o_{r['uid']}", boxes="", orig_w=0))
    if not rows:
        raise SystemExit(f"Open-i: no usable rows. Columns found: {ds.column_names}")
    df = pd.DataFrame(rows)
    print(f"Open-i: {len(df)} frontal images ({df.label.sum()} positive)")
    return df, lambda src: Image.open(src)


# ---------------------------------------------------------------- NIH ChestX-ray14 from Hugging Face (no account)
NIH_REPO = "alkzar90/NIH-Chest-X-ray-dataset"


def _hf_url(path):
    return f"https://huggingface.co/datasets/{NIH_REPO}/resolve/main/{path}"


def _extract_from_zip(zip_url, wanted, dst_dir, workers=8):
    """Copy the wanted files out of a remote zip using HTTP range requests (only those bytes are downloaded).
    Falls back to downloading the whole zip if range requests fail."""
    from concurrent.futures import ThreadPoolExecutor
    zip_url_orig = zip_url
    done = set()
    try:
        from remotezip import RemoteZip
        if zip_url.startswith("http"):  # resolve the Hugging Face redirect once, then range-read the CDN copy
            import requests
            zip_url = requests.head(zip_url, allow_redirects=True, timeout=60).url
        with RemoteZip(zip_url) as z:
            members = [m for m in z.namelist() if os.path.basename(m) in wanted]
        chunks = [members[i::workers] for i in range(workers)]

        def work(chunk):
            got = []
            if not chunk:
                return got
            with RemoteZip(zip_url) as zz:
                for m in chunk:
                    with open(os.path.join(dst_dir, os.path.basename(m)), "wb") as f:
                        f.write(zz.read(m))
                    got.append(os.path.basename(m))
            return got
        with ThreadPoolExecutor(workers) as ex:
            for g in ex.map(work, chunks):
                done |= set(g)
    except Exception as e:
        print(f"  range download failed ({type(e).__name__}: {e}); downloading the whole zip instead")
        from huggingface_hub import hf_hub_download
        rel = zip_url_orig.split("/resolve/main/")[1]
        p = hf_hub_download(NIH_REPO, rel, repo_type="dataset", local_dir="/tmp/nih_zip")
        with zipfile.ZipFile(p) as z:
            for m in z.namelist():
                b = os.path.basename(m)
                if b in wanted:
                    with open(os.path.join(dst_dir, b), "wb") as f:
                        f.write(z.read(m))
                    done.add(b)
        os.remove(p)
    return done


def nih_hf(raw_dir, cap, seed, n_zips=12):
    """Adult hospital: NIH Clinical Center. Pneumonia vs No Finding, plus the radiologist Pneumonia boxes
    from BBox_List_2017.csv (used to score Grad-CAM). Only the selected images are downloaded."""
    from huggingface_hub import hf_hub_download
    meta = pd.read_csv(hf_hub_download(NIH_REPO, "data/Data_Entry_2017_v2020.csv", repo_type="dataset"))
    bb = pd.read_csv(hf_hub_download(NIH_REPO, "data/BBox_List_2017.csv", repo_type="dataset"))
    bb = bb[bb.iloc[:, 1].astype(str).str.strip() == "Pneumonia"]
    boxes = {}
    for r in bb.itertuples(index=False):
        boxes.setdefault(r[0], []).append(f"{r[2]},{r[3]},{r[4]},{r[5]}")
    pos = meta[meta["Finding Labels"].str.contains("Pneumonia")]
    n_neg = max(0, (cap or 4 * len(pos)) - len(pos))
    neg = meta[meta["Finding Labels"] == "No Finding"]
    neg = neg[~neg["Patient ID"].isin(pos["Patient ID"])].sample(n=n_neg, random_state=seed)
    sel = pd.concat([pos.assign(label=1), neg.assign(label=0)])
    os.makedirs(raw_dir, exist_ok=True)
    todo = set(sel["Image Index"]) - set(os.listdir(raw_dir))
    print(f"NIH: {len(pos)} pneumonia + {len(neg)} no-finding selected; {len(todo)} to download "
          f"({len(boxes)} images have pneumonia boxes)")
    for i in range(1, n_zips + 1):
        if not todo:
            break
        url = _hf_url(f"data/images/images_{i:03d}.zip")
        got = _extract_from_zip(url, todo, raw_dir)
        todo -= got
        print(f"  images_{i:03d}.zip: {len(got)} extracted, {len(todo)} still to find", flush=True)
    have = set(os.listdir(raw_dir))
    sel = sel[sel["Image Index"].isin(have)]
    df = pd.DataFrame(dict(src=[os.path.join(raw_dir, f) for f in sel["Image Index"]], label=sel.label.values,
                           pid=("n_" + sel["Patient ID"].astype(str)).values,
                           boxes=[";".join(boxes.get(f, [])) for f in sel["Image Index"]], orig_w=1024))
    print(f"NIH: {len(df)} images ready, {int((df.boxes != '').sum())} with boxes")
    return df, lambda src: Image.open(src)


# ---------------------------------------------------------------- Kermany from Hugging Face (original file names)
def kermany_hf(raw_dir):
    from huggingface_hub import snapshot_download
    if not glob.glob(os.path.join(raw_dir, "**", "*.jpeg"), recursive=True):
        snapshot_download("Mahadih534/Chest_X-Ray_Images-Dataset", repo_type="dataset", local_dir=raw_dir,
                          max_workers=8)
    return kermany(raw_dir)


# ---------------------------------------------------------------- Kaggle versions (attached as notebook inputs)
def find_file(root, name):
    hits = glob.glob(os.path.join(root, "**", name), recursive=True)
    if not hits:
        raise SystemExit(f"Could not find {name} under {root}")
    return hits[0]


def rsna_kaggle(root):
    """Kaggle competition 'rsna-pneumonia-detection-challenge' (stage_2 CSVs + DICOMs)."""
    lab = pd.read_csv(find_file(root, "stage_2_train_labels.csv"))
    cls = pd.read_csv(find_file(root, "stage_2_detailed_class_info.csv")).drop_duplicates("patientId")
    cls = cls[cls["class"].isin(["Normal", "Lung Opacity"])]   # drop "No Lung Opacity / Not Normal"
    img_dir = os.path.dirname(find_file(root, f"{cls.patientId.iloc[0]}.dcm"))
    pos = lab[lab.Target == 1]
    boxes = pos.groupby("patientId").apply(
        lambda g: ";".join(f"{x},{y},{w},{h}" for x, y, w, h in g[["x", "y", "width", "height"]].values))
    df = pd.DataFrame(dict(
        src=[os.path.join(img_dir, f"{p}.dcm") for p in cls.patientId],
        label=(cls["class"] == "Lung Opacity").astype(int).values,
        pid=("r_" + cls.patientId).values,
        boxes=cls.patientId.map(boxes).fillna("").values,
        orig_w=1024))
    print(f"RSNA (Kaggle): {len(df)} usable images ({df.label.sum()} with opacity boxes)")
    return df, lambda src: dicom_to_pil(open(src, "rb").read())


def openi_kaggle(root):
    """Kaggle dataset 'raddar/chest-xrays-indiana-university' (reports CSV + projections CSV + PNGs)."""
    rep = pd.read_csv(find_file(root, "indiana_reports.csv"))
    proj = pd.read_csv(find_file(root, "indiana_projections.csv"))
    proj = proj[proj["projection"].str.lower().str.startswith("frontal")].drop_duplicates("uid")
    files = {os.path.basename(p): p for p in glob.glob(os.path.join(root, "**", "*.png"), recursive=True)}
    m = rep.merge(proj[["uid", "filename"]], on="uid")
    rows = []
    for _, r in m.iterrows():
        mesh = f"{r.get('MeSH', '')};{r.get('Problems', '')}"
        if OPENI_POS.search(mesh):
            label = 1
        elif str(r.get("MeSH", "")).strip().lower() == "normal":
            label = 0
        else:
            continue
        if r["filename"] in files:
            rows.append(dict(src=files[r["filename"]], label=label, pid=f"o_{r['uid']}", boxes="", orig_w=0))
    if not rows:
        raise SystemExit(f"Open-i (Kaggle): no usable images. Report columns: {list(rep.columns)}; "
                         f"projection columns: {list(proj.columns)}; PNG files found: {len(files)}")
    df = pd.DataFrame(rows)
    print(f"Open-i (Kaggle): {len(df)} frontal images ({df.label.sum()} positive)")
    return df, lambda src: Image.open(src)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kermany", help="folder containing the extracted ChestXRay2017.zip")
    ap.add_argument("--kermany_hf", help="download Kermany from Hugging Face into this folder")
    ap.add_argument("--nih_hf", help="download the needed NIH ChestX-ray14 images from Hugging Face into this folder")
    ap.add_argument("--rsna_zip"); ap.add_argument("--rsna_json")
    ap.add_argument("--openi", help="'hf' to load ykumards/open-i from Hugging Face")
    ap.add_argument("--rsna_kaggle", help="folder of the Kaggle RSNA competition input")
    ap.add_argument("--openi_kaggle", help="folder of the Kaggle Indiana University (Open-i) input")
    ap.add_argument("--out", default="data"); ap.add_argument("--cap", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    sources = []
    if a.kermany:
        sources.append(("kermany", lambda: kermany(a.kermany)))
    if a.kermany_hf:
        sources.append(("kermany", lambda: kermany_hf(a.kermany_hf)))
    if a.nih_hf:
        sources.append(("nih", lambda: nih_hf(a.nih_hf, a.cap, a.seed)))
    if a.rsna_zip and a.rsna_json:
        sources.append(("rsna", lambda: rsna(a.rsna_zip, a.rsna_json)))
    if a.rsna_kaggle:
        sources.append(("rsna", lambda: rsna_kaggle(a.rsna_kaggle)))
    if a.openi:
        sources.append(("openi", lambda: openi(os.path.join(a.out, "_openi_raw"))))
    if a.openi_kaggle:
        sources.append(("openi", lambda: openi_kaggle(a.openi_kaggle)))
    parts = []
    for name, build in sources:
        df, opener = build()
        df = group_split(cap_patients(df, a.cap, a.seed), a.seed)
        boxed = df.loc[df.boxes.fillna("") != "", "pid"].unique()
        df.loc[df.pid.isin(boxed), "split"] = "test"  # box-annotated patients are kept for Grad-CAM scoring
        df["client"] = name
        os.makedirs(os.path.join(a.out, "images", name), exist_ok=True)
        df["path"] = [os.path.join(a.out, "images", name, f"{i:06d}.png") for i in range(len(df))]
        keep = []
        for s, d in zip(df.src, df.path):
            try:
                if not os.path.exists(d):
                    save_png(opener(s), d)
                keep.append(True)
            except Exception as e:
                print("skip unreadable image:", s, type(e).__name__); keep.append(False)
        df = df[keep]
        parts.append(df)
        print(f"{name}: {len(df)} images, {df.label.mean():.2f} positive, {df.pid.nunique()} patients, "
              f"splits={df.split.value_counts().to_dict()}")
    out = pd.concat(parts)[["path", "label", "client", "split", "pid", "boxes", "orig_w"]]
    out.to_csv(os.path.join(a.out, "data.csv"), index=False)
    print("wrote", os.path.join(a.out, "data.csv"))


if __name__ == "__main__":
    main()
