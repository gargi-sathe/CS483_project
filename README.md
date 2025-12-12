# FaceForensics++ (C23) Forgery Localization — SVM + U-Net + DeepLabv3+
---

## What this project does

### 1) Frame-level detection (coarse)
Trains/evaluates a **traditional classifier (SVM)** to predict whether a frame is real or fake.

### 2) Pixel-level localization (fine)
Trains/evaluates **segmentation models** to predict a binary forgery mask:
- **U-Net**
- **DeepLabv3+**

### 3) Evaluation + visual evidence
Computes segmentation metrics (recommended):
- **Pixel Accuracy**
- **Dice Score**
- **Precision / Recall**
- **IoU (Jaccard)**

Generates qualitative visualizations (overlays / error cases) so results are interpretable.

---

## Dataset

**FaceForensics++** with **C23** compression (commonly used benchmark setting).

You will need access to the dataset through the official FaceForensics++ procedure/terms. This project assumes you already have the dataset locally (or mounted via Google Drive in Colab).

**Typical setup assumptions**
- Real + manipulated videos/frames
- Corresponding masks (ground truth forgery regions)
- Train/val/test split files (or a split strategy inside the notebook)

> Note: Folder naming can vary depending on how you downloaded/extracted FF++. The notebook expects you to set the dataset root path accordingly.

---

## Project structure

```

.
├── models.ipynb          # Main notebook (run top-to-bottom)
└── README.md

````

If your notebook saves elsewhere (e.g., `/content/drive/...`), that’s fine—just keep paths consistent.

---

## Environment

### Recommended (Google Colab)
- Runtime → **Change runtime type → GPU**
- Python 3.x
- PyTorch + torchvision
- OpenCV / PIL
- NumPy, Matplotlib
- scikit-learn (for SVM)

### Local (optional)
A CUDA-enabled GPU is strongly recommended for training segmentation models.

---

## Setup

### 1) Install dependencies
In Colab, run the first setup cell in the notebook. If you need a manual install block, this is the typical baseline:

```bash
pip install -U numpy opencv-python matplotlib scikit-learn tqdm
pip install -U torch torchvision --index-url https://download.pytorch.org/whl/cu121
````


### 2) Point to your dataset

Inside `models.ipynb`, set something like:

```python
DATA_ROOT = "/content/drive/MyDrive/FaceForensics++"
COMPRESSION = "c23"
```

---

## How to run

Open `models.ipynb` and run **top-to-bottom**.

Typical flow:

1. **Imports + config**
2. **Dataset indexing / frame extraction (or loading pre-extracted frames)**
3. **Train SVM detector**
4. **Train U-Net**
5. **Train DeepLabv3+**
6. **Evaluate on test split**
7. **Generate visualizations + save outputs**

---

## Outputs you should expect

### Metrics (segmentation)

At minimum, report on the test set:

* Pixel Accuracy
* Dice
* Precision
* Recall
* IoU

If you compare models (U-Net vs DeepLabv3+), show **per-metric comparison** and ideally **per-manipulation-type breakdown** if available.

### Visualizations (useful, not fluff)

Recommended plots/images to save:

* **Training curves**: loss vs epoch (and val loss if present)
* **Qualitative montage**: input frame | GT mask | predicted mask | overlay
* **Error case gallery**: false positives + false negatives (with overlays)
* **Metric-by-threshold curve**: Precision/Recall vs threshold (helps explain tradeoffs)
* **Per-video or per-manipulation-type boxplots** of Dice/IoU (shows stability, not just averages)

---

## Notes on speed (common Colab pain)

If extraction/loading feels “stupid slow”, it’s usually **CPU + I/O bound**, not GPU bound.

Practical tips:

* Cache extracted frames/masks to disk once (e.g., `.png` or `.npy`) and reuse.
* Use DataLoader settings: `num_workers > 0`, `pin_memory=True`
* Keep transforms lightweight (heavy augmentation can bottleneck)
* Prefer training on a **subset** for Colab (e.g., N videos per manipulation type)

---

## Troubleshooting

### “Got GPU but not utilizing GPU”

Common causes:

* Model/tensors never moved to `cuda`
* The bottleneck is data loading/extraction (GPU sits idle)
* You’re timing the wrong section (e.g., extraction instead of training)

Checklist:

```python
device = "cuda" if torch.cuda.is_available() else "cpu"
model = model.to(device)
x = x.to(device); y = y.to(device)
```

### NaN / empty-mask warnings

If you see “mean of empty slice” or mask density NaNs:

* Some samples may have **missing masks** or **all-zero masks**
* Your filtering/split might be excluding all fake masks accidentally
* A path mismatch can silently load nothing

Fix approach:

* Add assertions on loaded mask shapes and counts
* Log number of real/fake frames actually seen in each split

---

## Reproducibility

Recommended knobs to set in the notebook:

* Random seed (`random`, `numpy`, `torch`)
* Fixed train/val/test splits
* Save checkpoints + results to a timestamped folder

---
