# Explainable Federated Learning for Pneumonia Diagnosis across Heterogeneous Hospitals

Code for the paper *"Explainable Federated Deep Learning for Privacy-Preserving Pneumonia Diagnosis in Heterogeneous Healthcare Systems"* (Md. Navid Tanzim; manuscript in preparation, 2026).

**Question:** when hospitals really differ (children vs adults, different countries and scanners), does federated
learning keep Grad-CAM explanations reliable, and do heterogeneity-aware methods (FedProx, FedBN) help?

Three public chest X-ray collections act as three hospitals:

| Site | Data | Role |
|---|---|---|
| `kermany` | Kermany et al. pediatric chest X-rays (Guangzhou) | children |
| `nih` | NIH ChestX-ray14, Pneumonia vs No Finding, with radiologist pneumonia boxes | adults; boxes score Grad-CAM |
| `openi` | Indiana University chest X-rays (Open-i) | adults, a different hospital network |

Five training regimes are compared with a DenseNet-121: centralised, local only, FedAvg, FedProx, FedBN.

## Run it (Google Colab, no account or token needed)

1. Open `notebooks/fedxai_colab.ipynb` in Google Colab.
2. Runtime → Change runtime type → **T4 GPU**, then **Runtime → Run all**.

The notebook downloads the data from Hugging Face, prepares it, trains all runs (results saved to Google Drive,
finished runs are skipped after a disconnect) and produces the tables and figures.

## Run it elsewhere

```bash
pip install -r requirements.txt
python prepare_data.py --kermany_hf raw/kermany --nih_hf raw/nih --openi hf --out data --cap 4000
for s in 0 1 2; do for m in central local fedavg fedprox fedbn; do
  python fedxai.py --csv data/data.csv --method $m --seed $s --out results; done; done
for h in kermany openi; do for m in central fedavg fedprox fedbn; do
  python fedxai.py --csv data/data.csv --method $m --seed 0 --holdout $h --out results; done; done
python summarize.py --res results
python analysis.py --csv data/data.csv --res results
```

## Files

| File | What it does |
|---|---|
| `prepare_data.py` | Downloads the three datasets, defines labels, patient-level 70/10/20 splits, 256 px PNGs |
| `fedxai.py` | Trains one regime (central, local, fedavg, fedprox, fedbn), tests every site, Grad-CAM metrics |
| `summarize.py` | Accuracy and explainability tables (mean ± SD over seeds) |
| `analysis.py` | Chance baselines, paired per-image bootstrap tests (Holm), explanation similarity, paper figures |
| `notebooks/fedxai_colab.ipynb` | Runs everything on Colab |

## Data sources and licences

The datasets are not redistributed here; the code downloads them from their public copies.

- Kermany, Zhang & Goldbaum (2018), Mendeley Data, doi:10.17632/rscbjbr9sj.2 (CC BY 4.0); mirror
  `Mahadih534/Chest_X-Ray_Images-Dataset` on Hugging Face.
- Wang et al. (2017), NIH ChestX-ray14, NIH Clinical Center; mirror `alkzar90/NIH-Chest-X-ray-dataset`.
- Demner-Fushman et al. (2016), Indiana University chest X-ray collection (Open-i); `ykumards/open-i` (CC BY-NC-ND 4.0).

## Citation

```
[Add the paper's citation once published]
```

## Licence

Code: MIT (see `LICENSE`).
