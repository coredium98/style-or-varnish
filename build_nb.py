"""Builds the individual project notebook from a list of cells (same approach as Assignment 3)."""
import sys
import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

OUT = sys.argv[1]
cells = []
md = lambda s: cells.append(new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(new_code_cell(s.strip("\n")))

# ----------------------------------------------------------------------------------------------
md(r'''
# Style or varnish? Auditing what a CNN uses to date a painting

**MGSC 673, individual project, Zacharie Houle**

A CNN can estimate when a painting was made from its image alone. An old painting carries two kinds of clues about its date: its **style** (composition, brushwork, palette) and its **physical aging** (yellowed varnish, cracks, the colour cast of an old photograph). Only the style says something about when the artist worked; the aging is something a forger can fake. Coming from audit, the question that interests me is not only "how accurate is the model" but "what is the answer based on".

The notebook fine-tunes a ResNet-50 pre-trained on ImageNet to predict the year of creation of public-domain paintings from The Met, then tests how much the predictions depend on colour cast and other non-stylistic cues, with controlled counterfactual images, artificial aging, and per-artist residuals.

**Summary of results**: see section 9 (filled in once all runs are done).
''')

md(r'''
## How to reproduce

- Everything needed to reproduce this notebook (scripts, data lists, results of every run, and the 6 model checkpoints as a release) is also on GitHub: https://github.com/coredium98/style-or-varnish
- Environment: Python 3.12, PyTorch 2.14, torchvision 0.29, scikit-learn 1.7 (exact versions are printed in the first code cell). The ImageNet weights `ResNet50_Weights.IMAGENET1K_V2` are downloaded by torchvision on first use (internet needed once).
- Everything heavy (data, images, checkpoints, results) lives in one folder, `PROJECT_DIR` (default `~/mgsc673_project`, can be changed with the `PROJECT_DIR` environment variable). It is outside the OneDrive folder on purpose.
- Data: `MetObjects.csv` from https://github.com/metmuseum/openaccess (CC0) goes in `PROJECT_DIR/data/`. Submitted with the notebook: `selected.csv` (the 2,850 Met object IDs kept, with their metadata), `cleveland.csv` (the 832 Cleveland paintings), `download.py` and `download_cleveland.py`. `download.py` reads `selected.csv` and fetches the images from the Met Collection API (https://metmuseum.github.io) politely, one request at a time (about 90 minutes); it also writes `image_meta.jsonl`. `download_cleveland.py` does the same from the Cleveland Museum of Art Open Access API and keeps only images marked CC0. The images themselves are not redistributed.
- Each training run writes its results to `results/<run_id>.json` and its best weights to `checkpoints/<run_id>.pt`. If the JSON already exists the run is **not** trained again: its epoch log is printed back from the file. With the submitted `results/` folder (one JSON per run) and the 6 checkpoints of the final recipe (`checkpoints/E4b_layer4_soft_s0.pt` and `checkpoints/E5_*_layer4_soft_s*.pt`, about 570 MB, used by sections 6 and 7) the notebook runs top to bottom in about 10 minutes; without it, all training takes about 3 to 4 hours on an Apple M3 laptop. The sanity check of section 4.1 (overfitting 64 images) always trains live, so the training code is exercised on every run.
- Data modification notice (as asked by the Met's Open Access guidelines): the images used here are resized and cropped copies, and the metadata table is a filtered subset with derived columns (`year`, `span`, `artist_group`). They are not the Met's original files.
''')

# ----------------------------------------------------------------------------------------------
md(r'''
## 1. Setup
''')

code(r'''
import os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")  # CPU fallback if an op is not supported on MPS

import copy, gc, json, math, random, re, sys, time
from pathlib import Path

import numpy as np
import torch  # imported before scikit-learn: the other order loads two OpenMP runtimes on macOS and crashes
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import pandas as pd
import matplotlib.pyplot as plt
import sklearn
from PIL import Image
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from torchvision.models import resnet50, ResNet50_Weights
from torchvision.transforms import functional as TF

print("python", sys.version.split()[0], "| torch", torch.__version__, "| torchvision", torchvision.__version__,
      "| sklearn", sklearn.__version__, "| numpy", np.__version__, "| pandas", pd.__version__)

SMOKE = os.environ.get("PROJ_SMOKE") == "1"  # quick end-to-end test on a few hundred images
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
print("device:", DEVICE, "| smoke test:", SMOKE)

PROJECT_DIR = Path(os.environ.get("PROJECT_DIR", Path.home() / "mgsc673_project"))
PREFIX = "smoke_" if SMOKE else ""
DATA_DIR = PROJECT_DIR / "data"
IMAGE_DIR = PROJECT_DIR / "images"
CACHE_DIR = PROJECT_DIR / f"{PREFIX}cache"
RESULTS_DIR = PROJECT_DIR / f"{PREFIX}results"
CKPT_DIR = PROJECT_DIR / f"{PREFIX}checkpoints"
FIG_DIR = PROJECT_DIR / "smoke_figures" if SMOKE else Path.cwd()
LOG_FILE = PROJECT_DIR / f"{PREFIX}progress.log"
for d in (DATA_DIR, CACHE_DIR, RESULTS_DIR, CKPT_DIR, FIG_DIR):
    d.mkdir(parents=True, exist_ok=True)

SPLIT_SEED = 42
SEEDS = [0] if SMOKE else [0, 1, 2]
IMG = 224        # input size of the network
STORE = 232      # images are stored as 232x232 squares (ResNet50_Weights.IMAGENET1K_V2: resize 232, crop 224)
BATCH = 32
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def n_epochs(n):
    return 1 if SMOKE else n


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def sync():
    # GPU calls are asynchronous, so wait for them before reading the clock
    if DEVICE.type == "mps":
        torch.mps.synchronize()
    elif DEVICE.type == "cuda":
        torch.cuda.synchronize()


def log(msg):
    line = time.strftime("%Y-%m-%d %H:%M:%S ") + msg
    print(line, flush=True)
    with open(LOG_FILE, "a") as f:
        f.write(line + "\n")


# colours used in every figure
PINK, LIGHT_PINK, BG, PURPLE, GREY, TEAL = "#C2185B", "#F8BBD0", "#FFF5F8", "#6A1B9A", "#546E7A", "#00838F"


def style(ax):
    ax.grid(True, color=LIGHT_PINK, alpha=0.8)
    ax.set_facecolor(BG)
    for sp in ax.spines.values():
        sp.set_color(PINK)
''')

# ----------------------------------------------------------------------------------------------
md(r'''
## 2. Data

### 2.1 Which paintings

The Met publishes the metadata of about 500,000 objects (`MetObjects.csv`, CC0). I keep an object if:

- it is in the public domain (only those have a downloadable image);
- it is a painting: `Classification` contains "Paintings" in *European Paintings* and *The Robert Lehman Collection*. *The American Wing* leaves `Classification` empty, so there I use `Object Name == "Painting"` (miniatures on ivory are left out: no varnish, different medium);
- its recorded date range is 50 years or less (`Object End Date - Object Begin Date`), so the label is not too vague;
- it was made between 1400 and 1930.

The target is the middle of the date range. Drawings were the fallback in my proposal if paintings were too few; I left them out because paper yellows differently and has no varnish, so they would blur the exact cue I want to measure.

The filtering below runs on the full CSV when it is present, and checks that it gives the same list as `data/selected.csv` (the list `download.py` used). Without the CSV, the notebook uses `selected.csv` directly.
''')

code(r'''
# Generic labels that do not identify a hand are treated as "unknown artist"
UNKNOWN_RE = re.compile(r"(?i)^(|unknown( artist)?|anonymous|[a-z ,()\-]*\bpainter\b[^|]*)$")


def select_paintings(df):
    begin, end = df["Object Begin Date"], df["Object End Date"]
    base = df["Is Public Domain"] & (end >= begin) & ((end - begin) <= 50) & (begin >= 1400) & (end <= 1930)
    is_paintings_class = df["Classification"].fillna("").str.split("|").apply(lambda l: "Paintings" in l)
    european = df["Department"].isin(["European Paintings", "Robert Lehman Collection"]) & is_paintings_class
    american = (df["Department"] == "The American Wing") & (df["Object Name"] == "Painting")
    s = df[base & (european | american)].copy()
    s["year"] = (s["Object Begin Date"] + s["Object End Date"]) / 2.0
    s["span"] = s["Object End Date"] - s["Object Begin Date"]
    return s


def normalize_name(name):
    name = re.sub(r"\s*\(.*?\)\s*", " ", name.strip())  # "Rembrandt (Rembrandt van Rijn)" -> "Rembrandt"
    return re.sub(r"\s+", " ", name).strip().lower()


def build_groups(s):
    # Union-find over every named constituent and ULAN id of each painting. "Workshop of", "Follower of",
    # "Copy after"... live in Artist Prefix, so Artist Display Name already holds the master's name and a
    # workshop piece joins its master's group. A copy listing both the copyist and the original painter
    # links the two, which is what we want for leakage (conservative: a few groups get large).
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    keys_per_row = []
    for names, ulans in zip(s["Artist Display Name"].fillna(""), s["Artist ULAN URL"].fillna("")):
        keys = ["name:" + normalize_name(n) for n in str(names).split("|") if not UNKNOWN_RE.match(n.strip())]
        keys += ["ulan:" + u.strip().rstrip("/").split("/")[-1] for u in str(ulans).split("|") if u.strip().startswith("http")]
        keys_per_row.append(keys)
        for k in keys:
            find(k)
        for k in keys[1:]:
            ra, rb = find(keys[0]), find(k)
            if ra != rb:
                parent[rb] = ra
    s = s.copy()
    s["artist_group"] = [find(k[0]) if k else f"unknown:{oid}" for oid, k in zip(s["Object ID"], keys_per_row)]
    s["artist_unknown"] = [not k for k in keys_per_row]
    return s


selected = pd.read_csv(DATA_DIR / "selected.csv")
csv_path = DATA_DIR / "MetObjects.csv"
if csv_path.exists():
    met = pd.read_csv(csv_path, low_memory=False)
    rebuilt = build_groups(select_paintings(met))
    assert sorted(rebuilt["Object ID"]) == sorted(selected["object_id"]), "selection differs from selected.csv"
    assert (rebuilt.set_index("Object ID")["artist_group"] == selected.set_index("object_id")["artist_group"]).all()
    print(f"MetObjects.csv: {len(met):,} objects -> {len(rebuilt):,} paintings (same list as selected.csv)")
    del met, rebuilt
print(selected["Department"].value_counts().to_string())
print(f"{selected['artist_group'].nunique()} artist groups, {int(selected['artist_unknown'].sum())} paintings by unknown artists")
''')

md(r'''
### 2.2 Images

`download.py` saved each painting's web image (`primaryImageSmall`, about 600 pixels) with its short side resized to 256 pixels, as PNG (no second JPEG compression, which would blur the colour channels this project measures). Here each image is resized to a short side of 232 and centre-cropped to a 232x232 square, the preprocessing of the `IMAGENET1K_V2` weights before their final 224 crop. Everything is kept in memory as `uint8` (about 450 MB) and moved to the GPU, as in Assignment 3.

Old black-and-white archive photographs are a problem: the date is then partly readable from the photograph itself, and colour experiments do nothing on them. I drop every image whose mean HSV saturation is below 0.05 (threshold fixed before looking at the results) and count how many are dropped per century.
''')

code(r'''
def load_square(path, size=STORE):
    img = Image.open(path).convert("RGB")
    w, h = img.size
    scale = size / min(w, h)
    img = img.resize((max(size, round(w * scale)), max(size, round(h * scale))), Image.BICUBIC)
    w, h = img.size
    left, top = (w - size) // 2, (h - size) // 2
    return np.asarray(img.crop((left, top, left + size, top + size))), (w, h)


cache_file = CACHE_DIR / f"images_{STORE}.pt"
have = {int(p.stem) for p in IMAGE_DIR.glob("*.png")}
meta = selected[selected["object_id"].isin(have)].reset_index(drop=True)
if SMOKE:
    meta = meta.sample(n=min(300, len(meta)), random_state=0).reset_index(drop=True)

cached = torch.load(cache_file, weights_only=True) if cache_file.exists() else None
if cached is not None and cached["ids"] == [int(i) for i in meta["object_id"]]:
    X_all, aspect = cached["X"], cached["aspect"]
else:
    arrays, aspect = [], []
    for oid in meta["object_id"]:
        arr, (w, h) = load_square(IMAGE_DIR / f"{oid}.png")
        arrays.append(arr)
        aspect.append(w / h)
    X_all = torch.from_numpy(np.stack(arrays)).permute(0, 3, 1, 2).contiguous()
    torch.save({"ids": [int(i) for i in meta["object_id"]], "X": X_all, "aspect": aspect}, cache_file)
del cached
meta["aspect"] = aspect
print(f"{len(meta)} of {len(selected)} selected paintings have an image; tensor {tuple(X_all.shape)} {X_all.dtype}")

# mean HSV saturation of each image, to find black-and-white photographs
x = X_all.float() / 255
mx, mn = x.max(1).values, x.min(1).values
meta["saturation"] = ((mx - mn) / mx.clamp(min=1e-6)).mean((1, 2)).numpy()
bw = meta["saturation"] < 0.05
print(f"black-and-white photographs dropped: {int(bw.sum())}")
print((meta.loc[bw, "year"] // 100 * 100).astype(int).value_counts().sort_index().rename("dropped per century").to_string())
keep = ~bw.values
meta = meta[keep].reset_index(drop=True)
X_all = X_all[torch.from_numpy(keep)]
del x, mx, mn
''')

md(r'''
### 2.3 Train, validation and test split, by artist

If the same artist appears in training and test, the model can learn to recognize the artist's hand and simply recall that artist's dates, which inflates the score without telling anything about dating. So the split is made **by artist group** (section 2.1), with `StratifiedGroupKFold` stratified by century so each split covers the whole period. With 6 folds, fold 0 is the test set and fold 1 the validation set (about 1/6 each); the rest is the training set. Paintings by unknown artists only go into the training set: two of them could come from the same unidentified workshop.

The split is made **before** any exploration, and all the exploration in section 2.4 uses the training set only, so nothing about the test set influences my choices.
''')

code(r'''
def make_split(meta, seed=SPLIT_SEED, n_splits=6):
    known = meta[~meta["artist_unknown"]]
    century = (known["year"] // 100).astype(int)
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = list(sgkf.split(known, century, groups=known["artist_group"]))
    test_idx = known.index[folds[0][1]].to_numpy()
    val_idx = known.index[folds[1][1]].to_numpy()
    train_idx = np.setdiff1d(meta.index.to_numpy(), np.concatenate([test_idx, val_idx]))
    return train_idx, val_idx, test_idx


train_idx, val_idx, test_idx = make_split(meta)
meta["split"] = "train"
meta.loc[val_idx, "split"] = "val"
meta.loc[test_idx, "split"] = "test"

# leakage checks: no artist group on two sides, no unknown artist outside training
groups = {s: set(meta.loc[meta["split"] == s, "artist_group"]) for s in ("train", "val", "test")}
assert not (groups["train"] & groups["val"]) and not (groups["train"] & groups["test"]) and not (groups["val"] & groups["test"])
assert not meta.loc[meta["split"] != "train", "artist_unknown"].any()
print("artist groups shared between splits: 0 (checked)")
print(meta.groupby("split").agg(paintings=("object_id", "size"), artists=("artist_group", "nunique"),
                                mean_year=("year", "mean")).round(1).to_string())
''')

md(r'''
### 2.4 Looking at the training data

Everything here uses the training set only.
''')

code(r'''
tr = meta[meta["split"] == "train"]
fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
axes[0].hist(tr["year"], bins=np.arange(1400, 1951, 25), color=PINK, edgecolor="white")
axes[0].set(xlabel="Year (middle of the recorded range)", ylabel="Paintings", title="Target distribution")
axes[1].hist(tr["span"], bins=np.arange(0, 52, 2), color=PURPLE, edgecolor="white")
axes[1].set(xlabel="Width of the recorded date range (years)", ylabel="Paintings", title="How precise the labels are")
dep = pd.crosstab((tr["year"] // 100 * 100).astype(int), tr["Department"])
dep.plot.bar(stacked=True, ax=axes[2], color=[PINK, GREY, PURPLE], edgecolor="white", width=0.8)
axes[2].set(xlabel="Century", ylabel="Paintings", title="Department by century")
axes[2].legend(fontsize=7)
for ax in axes:
    style(ax)
plt.tight_layout()
plt.show()
print(f"exact dates (span 0): {(tr['span'] == 0).mean():.0%} of training paintings; median span {tr['span'].median():.0f} years")
''')

md(r'''
The department-by-century chart shows a confound: American paintings are almost all from the 18th and 19th centuries, while European paintings cover the whole period. A model could learn "looks American, so 19th century" instead of reading the age of the painting. The results are therefore also reported on European paintings only (sections 7 and 8).
''')

code(r'''
fig, axes = plt.subplots(5, 6, figsize=(15, 13))
centuries = [1400, 1500, 1600, 1700, 1800]
rng = np.random.default_rng(0)
for row, c in zip(axes, centuries):
    pool = tr.index[(tr["year"] // 100 * 100) == c].to_numpy()
    for ax, i in zip(row, rng.choice(pool, size=min(6, len(pool)), replace=False)):
        ax.imshow(X_all[i].permute(1, 2, 0).numpy())
        ax.set_title(f"{int(meta.loc[i, 'year'])}", fontsize=9)
    for ax in row:
        ax.axis("off")
    row[0].text(-0.15, 0.5, f"{c}s", transform=row[0].transAxes, rotation=90, va="center", fontsize=12, color=PINK)
plt.suptitle("Random training paintings by century (centre crop the model sees)", y=0.995)
plt.tight_layout()
plt.show()
''')

md(r'''
### 2.5 Colour in CIELAB, and how yellow the paintings get with age

To work on colour cast without touching the painting's own palette, I use the CIELAB colour space: `L*` is lightness, `a*` goes from green to magenta and `b*` from blue to **yellow**. Yellowed varnish and old photographs shift the whole image towards yellow, i.e. they raise the **mean** `b*` of the image. Shifting only that mean keeps every local colour contrast (the relative palette) intact. The conversion below follows the sRGB (D65) standard.

Before any model, a simple check: does the mean `b*` of a painting go down with its year? If it does, the shortcut "yellow means old" is available in the data.
''')

code(r'''
_M = torch.tensor([[0.4124564, 0.3575761, 0.1804375],
                   [0.2126729, 0.7151522, 0.0721750],
                   [0.0193339, 0.1191920, 0.9503041]])
_M_INV = torch.linalg.inv(_M)
_WHITE = torch.tensor([0.95047, 1.0, 1.08883])
_EPS, _KAPPA = 216 / 24389, 24389 / 27


def rgb_to_lab(rgb):
    # rgb: (N, 3, H, W) in [0, 1] -> lab: (N, 3, H, W), L in [0, 100]
    lin = torch.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    xyz = torch.einsum("ij,njhw->nihw", _M.to(rgb.device), lin) / _WHITE.to(rgb.device).view(1, 3, 1, 1)
    f = torch.where(xyz > _EPS, xyz.clamp(min=1e-12) ** (1 / 3), (_KAPPA * xyz + 16) / 116)
    return torch.stack([116 * f[:, 1] - 16, 500 * (f[:, 0] - f[:, 1]), 200 * (f[:, 1] - f[:, 2])], 1)


def lab_to_rgb(lab):
    fy = (lab[:, 0] + 16) / 116
    f = torch.stack([fy + lab[:, 1] / 500, fy, fy - lab[:, 2] / 200], 1)
    xyz = torch.where(f ** 3 > _EPS, f ** 3, (116 * f - 16) / _KAPPA) * _WHITE.to(lab.device).view(1, 3, 1, 1)
    lin = torch.einsum("ij,njhw->nihw", _M_INV.to(lab.device), xyz).clamp(0, 1)
    return torch.where(lin <= 0.0031308, 12.92 * lin, 1.055 * lin.clamp(min=1e-12) ** (1 / 2.4) - 0.055).clamp(0, 1)


# round trip check on real images
x = X_all[:16].float() / 255
print(f"RGB -> Lab -> RGB max error: {(lab_to_rgb(rgb_to_lab(x)) - x).abs().max():.2e}")

lab_means = []
for start in range(0, len(X_all), 256):
    lab_means.append(rgb_to_lab(X_all[start:start + 256, :, 4:4 + IMG, 4:4 + IMG].float() / 255).mean((2, 3)))
lab_means = torch.cat(lab_means).numpy()
meta["L_mean"], meta["a_mean"], meta["b_mean"] = lab_means[:, 0], lab_means[:, 1], lab_means[:, 2]
tr = meta[meta["split"] == "train"]
B_MEAN, B_SD, A_SD = tr["b_mean"].mean(), tr["b_mean"].std(), tr["a_mean"].std()

fig, ax = plt.subplots(figsize=(7, 4))
ax.scatter(tr["year"], tr["b_mean"], s=6, alpha=0.4, color=PURPLE)
by_c = tr.groupby(tr["year"] // 25 * 25)["b_mean"].mean()
ax.plot(by_c.index + 12.5, by_c.values, color=PINK, linewidth=2.5, label="mean per 25 years")
ax.set(xlabel="Year", ylabel="Mean b* of the image (yellowness)", title="Older paintings look more yellow (training set)")
ax.legend()
style(ax)
plt.show()
r = np.corrcoef(tr["year"], tr["b_mean"])[0, 1]
print(f"correlation year vs mean b*: {r:.2f} | training mean b* {B_MEAN:.1f}, sd {B_SD:.1f}")
''')

# ----------------------------------------------------------------------------------------------
md(r'''
## 3. Models and training helpers

### 3.1 Batches on the GPU

As in Assignment 3, the images stay on the GPU and the augmentation is done there: a random 224x224 crop out of the 232x232 square and a horizontal flip half of the time, for training only. Validation and test images get the centre crop. The images are then normalized with the ImageNet statistics, the ones the pre-trained weights expect.

The colour-cast jitter of experiment E5 also lives here: it adds a random offset to the mean `a*` and `b*` of each training image (uniform, up to 1.5 times the standard deviation of the mean `b*` across training paintings), which changes the global cast but not the palette.
''')

code(r'''
X_gpu = X_all.to(DEVICE)
_MEAN = torch.tensor(IMAGENET_MEAN, device=DEVICE).view(1, 3, 1, 1)
_STD = torch.tensor(IMAGENET_STD, device=DEVICE).view(1, 3, 1, 1)
OFF = (STORE - IMG) // 2


def batch_images(idx, train=False, cast_jitter=0.0, gen=None):
    # uint8 squares -> float images in [0, 1], cropped to IMG x IMG
    xb = X_gpu[torch.as_tensor(idx, device=DEVICE)].float() / 255
    if not train:
        return xb[:, :, OFF:OFF + IMG, OFF:OFF + IMG]
    n = xb.shape[0]
    i = torch.randint(0, STORE - IMG + 1, (n,), generator=gen).tolist()
    j = torch.randint(0, STORE - IMG + 1, (n,), generator=gen).tolist()
    flip = (torch.rand(n, generator=gen) < 0.5).tolist()
    out = torch.stack([xb[k, :, i[k]:i[k] + IMG, j[k]:j[k] + IMG] for k in range(n)])
    if any(flip):
        f = torch.tensor(flip, device=DEVICE)
        out[f] = out[f].flip(-1)
    if cast_jitter > 0:
        lab = rgb_to_lab(out)
        shift = (torch.rand(n, 2, generator=gen) * 2 - 1).to(DEVICE) * cast_jitter
        lab[:, 1] += shift[:, 0].view(n, 1, 1)
        lab[:, 2] += shift[:, 1].view(n, 1, 1)
        out = lab_to_rgb(lab)
    return out


def normalize(x):
    return (x - _MEAN) / _STD
''')

md(r'''
### 3.2 Targets and losses

The year is standardized with the mean and standard deviation of the **training** years only (the network predicts `z = (year - mean) / sd`), and every metric is converted back to years.

Three ways to learn the year are compared in section 5:

- **MSE** on `z`.
- **Huber** on `z`. Its threshold `delta` must be set on the standardized scale: PyTorch's default `delta = 1` would switch from squared to absolute error only at about 1 standard deviation (more than a century), making it almost the same as MSE. I set `delta = 25 / sd`, so errors beyond 25 years (the noise of a 50-year date range) are penalized linearly.
- **Classification** into 22 bins of 25 years (1400-1425, ..., 1925-1950), with cross-entropy; the predicted year is the expected value of the bin centres under the softmax.
- **Soft ordinal classification** (added in section 5.5 after seeing the first results): the same 22 bins, but the target is not a single bin. It is a Gaussian over the bin centres (standard deviation 25 years) centred on the recorded year, so a prediction one bin off is penalized less than one five bins off, and a painting recorded near the edge of a bin is not forced into one side of it.

With the classification losses, the spread of the predicted distribution (its standard deviation in years) is also a measure of the model's own uncertainty, used in section 6.
''')

code(r'''
y_all = meta["year"].to_numpy(dtype=np.float32)
Y_MEAN, Y_SD = float(y_all[train_idx].mean()), float(y_all[train_idx].std())
HUBER_DELTA = 25.0 / Y_SD
BIN_EDGES = np.arange(1400, 1951, 25)
BIN_CENTRES = torch.tensor((BIN_EDGES[:-1] + BIN_EDGES[1:]) / 2, dtype=torch.float32, device=DEVICE)
N_BINS = len(BIN_EDGES) - 1
y_gpu = torch.tensor(y_all, device=DEVICE)
bin_gpu = torch.tensor(np.clip(np.digitize(y_all, BIN_EDGES) - 1, 0, N_BINS - 1), device=DEVICE)
print(f"training years: mean {Y_MEAN:.0f}, sd {Y_SD:.0f} -> Huber delta {HUBER_DELTA:.3f}; {N_BINS} bins")


SOFT_SIGMA = 25.0  # years: width of the soft ordinal labels (one bin, about the noise of a 50-year range)
soft_gpu = torch.softmax(-((y_gpu[:, None] - BIN_CENTRES[None, :]) ** 2) / (2 * SOFT_SIGMA ** 2), dim=1)
CLASS_LOSSES = ("cls", "soft")


def n_outputs(loss_kind):
    return N_BINS if loss_kind in CLASS_LOSSES else 1


def loss_fn(out, idx, loss_kind):
    if loss_kind == "cls":
        return F.cross_entropy(out, bin_gpu[idx])
    if loss_kind == "soft":
        return -(soft_gpu[idx] * F.log_softmax(out, dim=1)).sum(1).mean()
    z = (y_gpu[idx] - Y_MEAN) / Y_SD
    if loss_kind == "huber":
        return F.huber_loss(out.squeeze(1), z, delta=HUBER_DELTA)
    return F.mse_loss(out.squeeze(1), z)


def to_years(out, loss_kind):
    if loss_kind in CLASS_LOSSES:
        return (out.softmax(1) * BIN_CENTRES).sum(1)
    return out.squeeze(1) * Y_SD + Y_MEAN


def to_spread(out, loss_kind):
    # standard deviation (years) of the predicted distribution over bins: the model's own uncertainty
    if loss_kind not in CLASS_LOSSES:
        return torch.full((out.shape[0],), float("nan"), device=out.device)
    p = out.softmax(1)
    m = (p * BIN_CENTRES).sum(1, keepdim=True)
    return (p * (BIN_CENTRES - m) ** 2).sum(1).sqrt()
''')

md(r'''
### 3.3 ResNet-50 with three training stages

ResNet-50 with the `IMAGENET1K_V2` weights. The last layer is replaced by a dropout (0.3) and a linear layer (2048 to 1, or to 22 for classification). The model can be trained in three stages:

- **frozen**: only the new head learns;
- **layer4**: the last residual block (15M of the 23.5M parameters) and the head learn;
- **full**: every layer learns.

The frozen part always stays in `eval()` mode and runs under `torch.no_grad()`. Otherwise batch normalization would overwrite the ImageNet statistics with statistics of 32 paintings at a time, even for layers that are supposed to be frozen (and it is also faster: no gradient is kept for the frozen layers).

Fine-tuning never starts from a random head: the head is first trained on frozen features (section 5.1), then copied into the network. A random head would send large, meaningless gradients into the pre-trained layers during the first steps.
''')

code(r'''
WEIGHTS = ResNet50_Weights.IMAGENET1K_V2


class PaintingDater(nn.Module):
    def __init__(self, n_out=1, p_drop=0.3, pretrained=True):
        super().__init__()
        base = resnet50(weights=WEIGHTS if pretrained else None)
        self.prefix = nn.Sequential(base.conv1, base.bn1, base.relu, base.maxpool, base.layer1, base.layer2, base.layer3)
        self.layer4 = base.layer4
        self.head = nn.Sequential(nn.Dropout(p_drop), nn.Linear(2048, n_out))
        self.set_stage("frozen")

    def set_stage(self, stage):
        self.stage = stage
        for p in self.prefix.parameters():
            p.requires_grad = stage == "full"
        for p in self.layer4.parameters():
            p.requires_grad = stage in ("layer4", "full")
        return self

    def train(self, mode=True):
        super().train(mode)
        if self.stage != "full":
            self.prefix.eval()   # frozen layers keep their ImageNet batch-norm statistics
        if self.stage == "frozen":
            self.layer4.eval()
        return self

    def features(self, x):
        with torch.set_grad_enabled(self.stage == "full" and torch.is_grad_enabled()):
            h = self.prefix(x)
        with torch.set_grad_enabled(self.stage != "frozen" and torch.is_grad_enabled()):
            h = self.layer4(h)
        return F.adaptive_avg_pool2d(h, 1).flatten(1)

    def forward(self, x):
        return self.head(self.features(x))


m = PaintingDater()
n_total = sum(p.numel() for p in m.parameters())
for stage in ("frozen", "layer4", "full"):
    m.set_stage(stage)
    print(f"{stage:>6}: {sum(p.numel() for p in m.parameters() if p.requires_grad):>11,} trainable of {n_total:,} parameters")
del m
''')

md(r'''
### 3.4 Small CNN trained from scratch (baseline)

To see what ImageNet brings on a domain as far from it as paintings, a small CNN of the same family as Assignment 3 is trained from scratch on the same images: a stride-2 stem, then three blocks of two 3x3 convolutions with batch normalization and max pooling (64, 128, 256 channels), global average pooling, dropout and a linear head. About 1.2M parameters. Its inputs are normalized with the mean and standard deviation of the training images.
''')

code(r'''
def conv_block(c_in, c_out):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class SmallCNN(nn.Module):
    def __init__(self, n_out=1):
        super().__init__()
        self.stage = "full"
        self.features_ = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True),  # 224 -> 112
            conv_block(32, 64),    # 112 -> 56
            conv_block(64, 128),   # 56 -> 28
            conv_block(128, 256),  # 28 -> 14
        )
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(256, n_out))

    def forward(self, x):
        return self.head(self.features_(x))


_xt = X_all[torch.as_tensor(train_idx)].float() / 255
CNN_MEAN = _xt.mean((0, 2, 3)).to(DEVICE).view(1, 3, 1, 1)
CNN_STD = _xt.std((0, 2, 3)).to(DEVICE).view(1, 3, 1, 1)
del _xt
print(f"SmallCNN: {sum(p.numel() for p in SmallCNN().parameters()):,} parameters")
''')

md(r'''
### 3.5 Training loop, metrics and resume

One loop trains every fine-tuned model. AdamW with two learning rates (the pre-trained layers learn slower than the new head), weight decay 0.01, one epoch of linear warm-up then a cosine decay, the scheduler stepping after every batch. After each epoch I record:

- the training loss (with augmentation and dropout on);
- a **clean training MAE**: the error on a fixed sample of 400 training paintings in `eval()` mode without augmentation, which is comparable with the validation MAE (the gap between the two is the overfitting);
- the validation MAE and loss.

The weights of the epoch with the lowest validation MAE are kept. At the end the run stores its predictions on the validation and test paintings. The test predictions are only looked at in section 7.
''')

code(r'''
@torch.no_grad()
def predict(model, idx, loss_kind, transform=None, prep="imagenet", batch_size=64, spread=False):
    model.eval()
    preds, spreads = [], []
    for start in range(0, len(idx), batch_size):
        xb = batch_images(idx[start:start + batch_size])
        if transform is not None:
            xb = transform(xb)
        xb = normalize(xb) if prep == "imagenet" else (xb - CNN_MEAN) / CNN_STD
        out = model(xb)
        preds.append(to_years(out, loss_kind).float().cpu())
        spreads.append(to_spread(out, loss_kind).float().cpu())
    if spread:
        return torch.cat(preds).numpy(), torch.cat(spreads).numpy()
    return torch.cat(preds).numpy()


def mae(pred, idx):
    return float(np.abs(pred - y_all[idx]).mean())


def make_optimizer(model, stage, total_steps, lr_backbone, lr_head=1e-3, weight_decay=0.01):
    head = list(model.head.parameters())
    head_ids = {id(p) for p in head}
    backbone = [p for p in model.parameters() if p.requires_grad and id(p) not in head_ids]
    groups = [{"params": head, "lr": lr_head}]
    if backbone:
        groups.append({"params": backbone, "lr": lr_backbone})
    opt = torch.optim.AdamW(groups, weight_decay=weight_decay)
    warmup = max(1, total_steps // 10)
    sched = torch.optim.lr_scheduler.SequentialLR(opt, [
        torch.optim.lr_scheduler.LinearLR(opt, start_factor=0.1, total_iters=warmup),
        torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, total_steps - warmup)),
    ], milestones=[warmup])
    return opt, sched


def epoch_line(run_id, row):
    val = f"val MAE {row['val_mae']:6.1f}" if row.get("val_mae") is not None else "val MAE    n/a"
    return (f"  {run_id} epoch {row['epoch']:>2}: train loss {row['train_loss']:.4f} | clean train MAE "
            f"{row['clean_train_mae']:6.1f} | {val} | {row['epoch_time_s']:.0f}s")


def split_signature():
    # identifies the exact data and split a result was computed on
    import hashlib
    h = hashlib.sha256()
    for a in (meta["object_id"].to_numpy(), train_idx, val_idx, test_idx):
        h.update(np.asarray(a, dtype=np.int64).tobytes())
    return h.hexdigest()[:16]


def run_experiment(run_id, train_fn, **kwargs):
    path = RESULTS_DIR / f"{run_id}.json"
    if path.exists():
        result = json.loads(path.read_text())
        if result.get("split_signature") != split_signature():
            raise RuntimeError(f"{path.name} was computed on another data split: delete the results folder to retrain")
        print(f"{run_id}: already trained, epoch log loaded from {path.name}")
        for row in result["history"]:
            print(epoch_line(run_id, row))
    else:
        log(f"{run_id}: training")
        result = train_fn(run_id, **kwargs)
        result["run_id"] = run_id
        result["split_signature"] = split_signature()
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(result))
        tmp.replace(path)  # a crash never leaves half a file behind
        gc.collect()
        if DEVICE.type == "mps":
            torch.mps.empty_cache()
    if result.get("val_mae") is not None:
        log(f"{run_id}: best val MAE {result['val_mae']:.1f} years at epoch {result['best_epoch']} | "
            f"training time {result['train_time_s'] / 60:.1f} min")
    return result
''')

code(r'''
# ---------- frozen features and the linear head (stage 1) ----------
FEATURE_FILE = CACHE_DIR / "resnet50_v2_features.pt"


@torch.no_grad()
def extract_features():
    if FEATURE_FILE.exists():
        cached = torch.load(FEATURE_FILE, weights_only=True)
        if cached["ids"] == [int(i) for i in meta["object_id"]]:
            return cached["feats"], cached["seconds"]
    model = PaintingDater().to(DEVICE).eval()
    sync()
    t0 = time.perf_counter()
    feats = []
    for start in range(0, len(meta), 64):
        idx = np.arange(start, min(start + 64, len(meta)))
        feats.append(model.features(normalize(batch_images(idx))).cpu())
    sync()
    seconds = time.perf_counter() - t0
    feats = torch.cat(feats)
    torch.save({"ids": [int(i) for i in meta["object_id"]], "feats": feats, "seconds": seconds}, FEATURE_FILE)
    del model
    return feats, seconds


FEATS, FEAT_SECONDS = extract_features()
FEATS_GPU = FEATS.to(DEVICE)
print(f"frozen ResNet-50 features: {tuple(FEATS.shape)}, extracted in {FEAT_SECONDS:.0f}s")


def train_head(tr_idx, loss_kind, seed=0, epochs=60, lr=1e-3, weight_decay=0.01, batch_size=64, p_drop=0.3):
    # trains dropout + linear on the cached 2048-d features (seconds)
    set_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    head = nn.Sequential(nn.Dropout(p_drop), nn.Linear(2048, n_outputs(loss_kind))).to(DEVICE)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)
    steps = epochs * math.ceil(len(tr_idx) / batch_size)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    tr_idx = np.asarray(tr_idx)
    for _ in range(epochs):
        head.train()
        for b in torch.randperm(len(tr_idx), generator=gen).split(batch_size):
            idx = tr_idx[b.numpy()]
            loss = loss_fn(head(FEATS_GPU[idx]), idx, loss_kind)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    return head.eval()


@torch.no_grad()
def head_predict(head, idx, loss_kind):
    return to_years(head(FEATS_GPU[np.asarray(idx)]), loss_kind).cpu().numpy()
''')

code(r'''
# ---------- fine-tuning loop (stages layer4 and full, and the small CNN) ----------
CLEAN_TRAIN = np.random.default_rng(1).choice(train_idx, size=min(400, len(train_idx)), replace=False)


def train_model(run_id, stage, loss_kind, epochs, seed, tr_idx=None, va_idx=None, cast_jitter=0.0,
                lr_backbone=None, model_kind="resnet", eval_test=True, save_ckpt=True, extra_eval=None,
                p_drop=0.3, weight_decay=0.01):
    set_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    tr_idx = np.asarray(train_idx if tr_idx is None else tr_idx)
    va_idx = val_idx if va_idx is None else va_idx
    clean_idx = np.intersect1d(CLEAN_TRAIN, tr_idx) if len(np.intersect1d(CLEAN_TRAIN, tr_idx)) >= 100 else tr_idx[:400]
    if model_kind == "cnn":
        model = SmallCNN(n_outputs(loss_kind)).to(DEVICE)
        prep, lr_backbone, lr_head = "cnn", lr_backbone or 1e-3, 1e-3
    else:
        model = PaintingDater(n_outputs(loss_kind), p_drop=p_drop).to(DEVICE)
        head = train_head(tr_idx, loss_kind, seed=seed, p_drop=p_drop, weight_decay=weight_decay)
        model.head.load_state_dict(head.state_dict())  # warm start
        model.set_stage(stage)
        prep, lr_head = "imagenet", 1e-3
        lr_backbone = lr_backbone or (1e-4 if stage == "layer4" else 3e-5)
    steps_per_epoch = math.ceil(len(tr_idx) / BATCH)
    opt, sched = make_optimizer(model, stage, epochs * steps_per_epoch, lr_backbone, lr_head, weight_decay=weight_decay)

    history, best_mae, best_epoch, best_state, train_time = [], float("inf"), None, None, 0.0
    for epoch in range(1, epochs + 1):
        sync()
        t0 = time.perf_counter()
        model.train()
        total, count = 0.0, 0
        for b in torch.randperm(len(tr_idx), generator=gen).split(BATCH):
            idx = tr_idx[b.numpy()]
            xb = batch_images(idx, train=True, cast_jitter=cast_jitter, gen=gen)
            xb = normalize(xb) if prep == "imagenet" else (xb - CNN_MEAN) / CNN_STD
            loss = loss_fn(model(xb), idx, loss_kind)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * len(idx)
            count += len(idx)
        sync()
        epoch_time = time.perf_counter() - t0
        train_time += epoch_time
        row = {"epoch": epoch, "train_loss": total / count, "epoch_time_s": epoch_time,
               "clean_train_mae": mae(predict(model, clean_idx, loss_kind, prep=prep), clean_idx)}
        if va_idx is not None and len(va_idx):
            val_pred = predict(model, va_idx, loss_kind, prep=prep)
            row["val_mae"] = mae(val_pred, va_idx)
            if row["val_mae"] < best_mae:
                best_mae, best_epoch = row["val_mae"], epoch
                best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
        else:
            row["val_mae"] = None
        history.append(row)
        print(epoch_line(run_id, row), flush=True)

    if best_state is not None:
        model.load_state_dict(best_state)
    else:
        best_epoch = epochs
    result = {"stage": stage, "loss_kind": loss_kind, "epochs": epochs, "seed": seed, "cast_jitter": cast_jitter,
              "model_kind": model_kind, "lr_backbone": lr_backbone, "n_train": int(len(tr_idx)),
              "p_drop": p_drop, "weight_decay": weight_decay,
              "history": history, "best_epoch": best_epoch, "train_time_s": train_time,
              "val_mae": None if va_idx is None or not len(va_idx) else best_mae}
    if va_idx is not None and len(va_idx):
        result["val_idx"] = [int(i) for i in va_idx]
        result["val_pred"] = [float(v) for v in predict(model, va_idx, loss_kind, prep=prep)]
    if eval_test:
        result["test_pred"] = [float(v) for v in predict(model, test_idx, loss_kind, prep=prep)]
    if extra_eval is not None:
        result["extra_idx"] = [int(i) for i in extra_eval]
        result["extra_pred"] = [float(v) for v in predict(model, np.asarray(extra_eval), loss_kind, prep=prep)]
    if save_ckpt:
        torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, CKPT_DIR / f"{run_id}.pt")
    del model, opt, sched, best_state
    return result


def load_model(run):
    # rebuilds a trained model from its checkpoint, on any device
    model = (SmallCNN if run["model_kind"] == "cnn" else PaintingDater)(n_outputs(run["loss_kind"]))  # dropout rate does not change the weights
    if run["model_kind"] != "cnn":
        model.set_stage(run["stage"])
    state = torch.load(CKPT_DIR / f"{run['run_id']}.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    return model.to(DEVICE).eval()
''')

code(r'''
# ---------- metrics used everywhere ----------
def metrics(pred, idx):
    y = y_all[idx]
    err = pred - y
    century = (y // 100).astype(int)
    within = [np.corrcoef(pred[century == c], y[century == c])[0, 1] for c in np.unique(century)
              if (century == c).sum() >= 10 and y[century == c].std() > 0 and pred[century == c].std() > 0]
    return {"MAE": np.abs(err).mean(), "RMSE": np.sqrt((err ** 2).mean()),
            "within 10 y": (np.abs(err) <= 10).mean(), "within 25 y": (np.abs(err) <= 25).mean(),
            "sd(pred)/sd(true)": pred.std() / y.std(), "slope": np.polyfit(y, pred, 1)[0],
            "within-century r": float(np.nanmean(within)) if within else np.nan}


def cluster_bootstrap(values, idx, n_boot=None, seed=0):
    # 95% interval of the mean of `values` (one per painting), resampling ARTISTS with replacement:
    # paintings by the same artist are not independent. Painting-weighted mean.
    n_boot = n_boot or (300 if SMOKE else 5000)
    if len(idx) == 0:
        return float("nan"), float("nan"), float("nan")
    g = meta.loc[idx, "artist_group"].to_numpy()
    uniq, inv = np.unique(g, return_inverse=True)
    sums = np.bincount(inv, weights=values)
    counts = np.bincount(inv)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(uniq), size=(n_boot, len(uniq)))
    boot = sums[draws].sum(1) / counts[draws].sum(1)
    return float(np.mean(values)), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def fmt_ci(t):
    return f"{t[0]:+.1f} [{t[1]:+.1f}, {t[2]:+.1f}]"


def paired_delta(pred_a, pred_b, idx):
    # change in absolute error going from model a to model b, on the same paintings (negative = b is better)
    d = np.abs(np.asarray(pred_b) - y_all[idx]) - np.abs(np.asarray(pred_a) - y_all[idx])
    return cluster_bootstrap(d, idx)


def val_delta(run_a, run_b):
    assert run_a["val_idx"] == run_b["val_idx"]
    return fmt_ci(paired_delta(run_a["val_pred"], run_b["val_pred"], np.array(run_a["val_idx"])))


def train_val_gap(run):
    # overfitting at the kept epoch: validation MAE minus clean training MAE
    return run["val_mae"] - run["history"][run["best_epoch"] - 1]["clean_train_mae"]
''')

# ----------------------------------------------------------------------------------------------
md(r'''
## 4. Sanity checks before the real runs

### 4.1 Can the network learn at all? (overfit 64 paintings)

If the training code is right, a network that can update its last block should drive the error on 64 paintings close to zero when trained on them alone for a while. This run always trains live (it takes under two minutes), so the training code is exercised every time the notebook runs.
''')

code(r'''
tiny = np.random.default_rng(0).choice(train_idx, size=min(64, len(train_idx)), replace=False)
set_seed(0)
model = PaintingDater().to(DEVICE).set_stage("layer4")
opt = torch.optim.AdamW([{"params": model.head.parameters(), "lr": 1e-3},
                         {"params": model.layer4.parameters(), "lr": 3e-4}], weight_decay=0.0)
for epoch in range(1, (3 if SMOKE else 30) + 1):
    model.train()
    for b in torch.randperm(len(tiny)).split(BATCH):
        idx = tiny[b.numpy()]
        loss = loss_fn(model(normalize(batch_images(idx))), idx, "mse")
        opt.zero_grad()
        loss.backward()
        opt.step()
    if epoch % 5 == 0 or epoch == 1:
        print(f"epoch {epoch:>2}: MAE on the 64 training paintings {mae(predict(model, tiny, 'mse'), tiny):6.1f} years")
del model, opt
''')

md(r'''
### 4.2 Near-duplicates across splits

The split by artist does not catch the same painting recorded twice, or a copy by an unknown hand. I compare every validation and test painting with every training painting using the cosine similarity of their frozen ResNet-50 features. Pairs at 0.95 or more (threshold fixed in advance) are treated as duplicates and the validation or test painting is removed. The closest pairs are shown so the threshold can be judged by eye.
''')

code(r'''
DUP_THRESHOLD = 0.95
f = F.normalize(FEATS, dim=1)
sim = f[np.concatenate([val_idx, test_idx])] @ f[train_idx].T
best_sim, best_j = sim.max(1)
held = np.concatenate([val_idx, test_idx])
order = best_sim.argsort(descending=True)[:6].numpy()
fig, axes = plt.subplots(2, 6, figsize=(15, 5.5))
for col, k in enumerate(order):
    a, b = held[k], train_idx[best_j[k].item()]
    for row, i in enumerate((a, b)):
        axes[row, col].imshow(X_all[i].permute(1, 2, 0).numpy())
        axes[row, col].set_title(f"{meta.loc[i, 'split']} {int(meta.loc[i, 'year'])}", fontsize=8)
        axes[row, col].axis("off")
    axes[0, col].text(0.5, -0.12, f"cos {best_sim[k]:.3f}", transform=axes[0, col].transAxes, ha="center", fontsize=9)
plt.suptitle("Closest validation/test painting (top) and training painting (bottom)")
plt.tight_layout()
plt.show()

dups = held[(best_sim >= DUP_THRESHOLD).numpy()]
print(f"{len(dups)} validation/test paintings at cosine >= {DUP_THRESHOLD} from a training painting: removed")
val_idx = np.setdiff1d(val_idx, dups)
test_idx = np.setdiff1d(test_idx, dups)
meta.loc[dups, "split"] = "removed"
print(f"final split: {len(train_idx)} train, {len(val_idx)} validation, {len(test_idx)} test")
del f, sim
''')

md(r'''
### 4.3 Baselines that do not look at the painting's content

Any model has to beat these to have learned something from the image:

- predict the mean training year for everything;
- predict the mean training year **of the painting's department** (the American vs European shortcut);
- a ridge regression on the shape of the image (aspect ratio and the resolution of the original web image): if this works, the format of the painting or the age of its digitization leaks the date.

Validation MAE only here; the test values are in section 7.
''')

code(r'''
def baseline_preds(idx):
    tr = meta.loc[train_idx]
    out = {"mean year": np.full(len(idx), Y_MEAN)}
    dep_mean = tr.groupby("Department")["year"].mean()
    out["department mean"] = meta.loc[idx, "Department"].map(dep_mean).fillna(Y_MEAN).to_numpy()
    shape_cols = ["aspect"]
    img_meta_path = DATA_DIR / "image_meta.jsonl"
    if img_meta_path.exists():
        im = pd.DataFrame([json.loads(l) for l in img_meta_path.read_text().splitlines()]).drop_duplicates("object_id")
        sizes = meta[["object_id"]].merge(im[["object_id", "orig_w", "orig_h"]], on="object_id", how="left")
        meta["orig_px"] = np.log(sizes["orig_w"] * sizes["orig_h"]).fillna(0).to_numpy()
        shape_cols.append("orig_px")
    ridge = Ridge(alpha=1.0).fit(meta.loc[train_idx, shape_cols], y_all[train_idx])
    out["image shape (ridge)"] = ridge.predict(meta.loc[idx, shape_cols])
    return out


for name, p in baseline_preds(val_idx).items():
    print(f"{name:>22}: validation MAE {mae(p, val_idx):5.1f} years")
''')

# ----------------------------------------------------------------------------------------------
md(r'''
## 5. Experiments: one decision at a time

Each experiment answers one question, and its answer decides the next step. All decisions use the **validation** set only. The table at the end of the section (5.6) collects them.

### 5.1 E1. How far does transfer go with the network frozen?

The linear head on frozen ImageNet features, for the three ways of learning the year. This also gives the warm-start heads for fine-tuning.
''')

code(r'''
E1 = {}
for loss_kind in ("mse", "huber", "cls"):
    head = train_head(train_idx, loss_kind, seed=0)
    E1[loss_kind] = mae(head_predict(head, val_idx, loss_kind), val_idx)
    print(f"frozen ResNet-50 + linear head ({loss_kind:>5}): validation MAE {E1[loss_kind]:5.1f} years")
print(f"(mean-year baseline: {mae(np.full(len(val_idx), Y_MEAN), val_idx):.1f} years)")
''')

md(r'''
### 5.2 E2. How much of the network should be unfrozen?

Three thousand paintings is little for 23.5M parameters, so unfreezing everything could overfit. I compare, from the same warm-started head and with MSE:

- **layer4**: last block + head, learning rate 1e-4 for the block, 8 epochs;
- **full**: every layer, learning rate 3e-5 for the pre-trained layers (lower, since there are many more of them), 10 epochs.

The frozen result is E1. The stage with the lowest validation MAE is kept for everything that follows.
''')

code(r'''
STAGE_EPOCHS = {"layer4": 8, "full": 10}
E2 = {stage: run_experiment(f"E2_{stage}_mse_s0", train_model, stage=stage, loss_kind="mse",
                            epochs=n_epochs(STAGE_EPOCHS[stage]), seed=0)
      for stage in ("layer4", "full")}
for stage, r in E2.items():
    gap = r["val_mae"] - r["history"][r["best_epoch"] - 1]["clean_train_mae"]
    print(f"{stage:>6}: validation MAE {r['val_mae']:.1f} (best epoch {r['best_epoch']}), train-val gap {gap:.1f} years")
print(f"frozen: validation MAE {E1['mse']:.1f}")
BEST_STAGE = min(E2, key=lambda s: E2[s]["val_mae"])
E2_STAGE = BEST_STAGE
print(f"-> decision: stage '{BEST_STAGE}' is kept")
''')

code(r'''
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for ax, (stage, r) in zip(axes, E2.items()):
    ep = [h["epoch"] for h in r["history"]]
    ax.plot(ep, [h["clean_train_mae"] for h in r["history"]], color=PINK, linewidth=2.2, label="Training (clean)")
    ax.plot(ep, [h["val_mae"] for h in r["history"]], color=PURPLE, linewidth=2.2, label="Validation")
    ax.axhline(E1["mse"], color=GREY, linestyle="--", label="Frozen (E1)")
    ax.set(xlabel="Epoch", ylabel="MAE (years)", title=f"E2: unfreeze {stage}")
    ax.legend()
    style(ax)
plt.tight_layout()
plt.show()
''')

md(r'''
### 5.3 E3. MSE or Huber?

The labels are noisy (the true year can be anywhere in a date range of up to 50 years), and MSE gives a lot of weight to large errors. Huber with `delta = 25 / sd` treats errors beyond 25 years linearly. Same stage and epochs as the E2 winner.
''')

code(r'''
E3_huber = run_experiment(f"E3_{BEST_STAGE}_huber_s0", train_model, stage=BEST_STAGE, loss_kind="huber",
                          epochs=n_epochs(STAGE_EPOCHS[BEST_STAGE]), seed=0)
reg_runs = {"mse": E2[BEST_STAGE], "huber": E3_huber}
for k, r in reg_runs.items():
    print(f"{k:>5}: validation MAE {r['val_mae']:.1f}")
BEST_REG = min(reg_runs, key=lambda k: reg_runs[k]["val_mae"])
print(f"-> decision: '{BEST_REG}' is the regression loss kept")
''')

md(r'''
### 5.4 E4. Regression or classification into 25-year bins?

Classification lets the model express uncertainty (a painting can be "1600-1625 or 1625-1650"), and its expected year can be compared with the regression in years.
''')

code(r'''
E4_cls = run_experiment(f"E4_{BEST_STAGE}_cls_s0", train_model, stage=BEST_STAGE, loss_kind="cls",
                        epochs=n_epochs(STAGE_EPOCHS[BEST_STAGE]), seed=0)
print(f"regression ({BEST_REG}): validation MAE {reg_runs[BEST_REG]['val_mae']:.1f}")
print(f"classification (22 bins): validation MAE {E4_cls['val_mae']:.1f}")
candidates = {BEST_REG: reg_runs[BEST_REG], "cls": E4_cls}
BEST_LOSS = min(candidates, key=lambda k: candidates[k]["val_mae"])
BASE_RUN = candidates[BEST_LOSS]
print(f"-> decision: stage '{BEST_STAGE}', loss '{BEST_LOSS}'")
''')

md(r'''
### 5.5 E4b. Responding to overfitting

The training histories of E2 to E4 show the same pattern: the clean training error falls to a few years while the validation error stays far above it. The model memorizes the training paintings (and their artists) much better than it generalizes to new artists. Two responses, each run once from the same starting point:

- **soft ordinal labels** (section 3.2): the model is no longer pushed to put all its probability on one 25-year bin, which is a target it cannot meet anyway given label noise of up to ±25 years;
- **stronger regularization**: dropout 0.5 instead of 0.3 before the last layer and weight decay 0.05 instead of 0.01;
- both together.

Each variant is compared with the E4 recipe on the **same validation paintings** (paired difference in absolute error, 95% interval from resampling artists). The one with the lowest validation MAE becomes the final recipe. With one seed per variant, a difference whose interval contains zero is a tie, and I say so.
''')

code(r'''
RECIPE = {"loss_kind": BEST_LOSS, "p_drop": 0.3, "weight_decay": 0.01}
VARIANTS = {"soft": {"loss_kind": "soft", "p_drop": 0.3, "weight_decay": 0.01},
            "reg": {"loss_kind": BEST_LOSS, "p_drop": 0.5, "weight_decay": 0.05},
            "soft-reg": {"loss_kind": "soft", "p_drop": 0.5, "weight_decay": 0.05}}
if BEST_LOSS not in CLASS_LOSSES:  # soft labels only make sense for the classification head
    VARIANTS = {"reg": VARIANTS["reg"]}
E4b = {BEST_LOSS: (BASE_RUN, RECIPE)}
for tag, kw in VARIANTS.items():
    E4b[tag] = (run_experiment(f"E4b_{BEST_STAGE}_{tag}_s0", train_model, stage=BEST_STAGE,
                               epochs=n_epochs(STAGE_EPOCHS[BEST_STAGE]), seed=0, **kw), kw)
rows = []
for tag, (r, kw) in E4b.items():
    rows.append({"Variant": tag, "Val MAE": round(r["val_mae"], 1), "Train-val gap": round(train_val_gap(r), 1),
                 f"Change vs {BEST_LOSS} [95% CI]": "-" if r is BASE_RUN else val_delta(BASE_RUN, r)})
print(pd.DataFrame(rows).to_string(index=False))
TAG = min(E4b, key=lambda k: E4b[k][0]["val_mae"])
BASE_RUN, RECIPE = E4b[TAG]
BEST_LOSS = RECIPE["loss_kind"]
print(f"-> decision: variant '{TAG}' ({RECIPE})")
''')

md(r'''
**Robustness check of E2.** The amount of unfreezing was chosen with MSE, and the loss has changed since. The decision could depend on the loss (an interaction), so the other stage is trained once more with the final recipe before the recipe is frozen for E5.
''')

code(r'''
other_stage = [s for s in STAGE_EPOCHS if s != BEST_STAGE][0]
E2check = run_experiment(f"E2check_{other_stage}_{TAG}_s0", train_model, stage=other_stage,
                         epochs=n_epochs(STAGE_EPOCHS[other_stage]), seed=0, **RECIPE)
print(f"{BEST_STAGE} + {TAG}: val MAE {BASE_RUN['val_mae']:.1f} | {other_stage} + {TAG}: val MAE {E2check['val_mae']:.1f} "
      f"| {other_stage} minus {BEST_STAGE}: {val_delta(BASE_RUN, E2check)}")
if E2check["val_mae"] < BASE_RUN["val_mae"]:
    BEST_STAGE, BASE_RUN = other_stage, E2check
print(f"-> decision: final recipe = stage '{BEST_STAGE}', variant '{TAG}' ({RECIPE})")
''')

md(r'''
### 5.6 E5. Does colour cast carry part of the prediction? (3 seeds each)

This is the experiment that tests the question of the project directly. The final recipe is trained again with **colour-cast jitter** (random shift of the mean `a*` and `b*` of each training image, section 3.1). A model trained this way cannot rely on how yellow a painting looks overall. If its error is clearly higher than the same recipe without jitter, the colour cast was carrying part of the prediction.

Seed 0 without jitter is the run that won section 5.5. Both arms are trained with 3 seeds, so a difference smaller than the spread between seeds is not taken as a result.
''')

code(r'''
CAST = 1.5 * B_SD
E5 = {"none": [BASE_RUN], "cast": []}
for seed in SEEDS:
    if seed != 0:
        E5["none"].append(run_experiment(f"E5_none_{BEST_STAGE}_{TAG}_s{seed}", train_model, stage=BEST_STAGE,
                                         epochs=n_epochs(STAGE_EPOCHS[BEST_STAGE]), seed=seed, **RECIPE))
    E5["cast"].append(run_experiment(f"E5_cast_{BEST_STAGE}_{TAG}_s{seed}", train_model, stage=BEST_STAGE,
                                     epochs=n_epochs(STAGE_EPOCHS[BEST_STAGE]), seed=seed, cast_jitter=CAST, **RECIPE))
for arm, runs in E5.items():
    v = [r["val_mae"] for r in runs]
    print(f"{arm:>5}: validation MAE per seed {[round(x, 1) for x in v]} -> {np.mean(v):.1f} ± {np.std(v, ddof=1) if len(v) > 1 else 0:.1f}")
ens = {arm: np.mean([r["val_pred"] for r in runs], 0) for arm, runs in E5.items()}
print(f"3-seed ensembles, cast jitter vs none (validation): {fmt_ci(paired_delta(ens['none'], ens['cast'], val_idx))} years")
print(f"(cast jitter amplitude: ±{CAST:.1f} on mean a* and b*)")
''')

md(r'''
### 5.7 E6. What does ImageNet bring? Small CNN from scratch

Same images, same loss as the final recipe, 60 epochs (with about 2,000 training paintings and batches of 32, that is about 3,800 updates; the 30 epochs first planned would have been fewer than 2,000 and would have under-trained it).
''')

code(r'''
E6 = run_experiment(f"E6_cnn_{BEST_LOSS}_s0", train_model, stage="full", loss_kind=BEST_LOSS,
                    epochs=n_epochs(60), seed=0, model_kind="cnn")
print(f"small CNN from scratch: validation MAE {E6['val_mae']:.1f} | ResNet-50 recipe: {BASE_RUN['val_mae']:.1f}")
fig, ax = plt.subplots(figsize=(7, 4))
ep = [h["epoch"] for h in E6["history"]]
ax.plot(ep, [h["clean_train_mae"] for h in E6["history"]], color=PINK, linewidth=2.2, label="Training (clean)")
ax.plot(ep, [h["val_mae"] for h in E6["history"]], color=PURPLE, linewidth=2.2, label="Validation")
ax.axhline(BASE_RUN["val_mae"], color=GREY, linestyle="--", label="ResNet-50 (validation)")
ax.set(xlabel="Epoch", ylabel="MAE (years)", title="E6: small CNN trained from scratch")
ax.legend()
style(ax)
plt.show()
''')

md(r'''
### 5.8 Would more paintings help? (learning curve)

The proposal hoped for about 10,000 paintings; The Met has about 2,800 that fit the filters. To see what the smaller dataset costs, the frozen head and the final recipe are trained on 25% and 50% of the training paintings (same validation set).
''')

code(r'''
rng = np.random.default_rng(0)
perm = rng.permutation(train_idx)
LC = []
for frac in (0.25, 0.5, 1.0):
    sub = np.sort(perm[:round(len(perm) * frac)])
    head = train_head(sub, BEST_LOSS)
    LC.append({"fraction": frac, "paintings": len(sub), "model": "frozen", "val MAE": mae(head_predict(head, val_idx, BEST_LOSS), val_idx)})
    if frac < 1.0:
        r = run_experiment(f"LC_{BEST_STAGE}_{TAG}_f{round(frac * 100)}_s0", train_model, stage=BEST_STAGE,
                           epochs=n_epochs(STAGE_EPOCHS[BEST_STAGE]), seed=0, tr_idx=sub, eval_test=False, **RECIPE)
        LC.append({"fraction": frac, "paintings": len(sub), "model": "fine-tuned", "val MAE": r["val_mae"]})
LC.append({"fraction": 1.0, "paintings": len(train_idx), "model": "fine-tuned", "val MAE": BASE_RUN["val_mae"]})
lc = pd.DataFrame(LC)
fig, ax = plt.subplots(figsize=(6.5, 4))
for (name, d), color in zip(lc.groupby("model"), (PURPLE, GREY)):
    ax.plot(d["paintings"], d["val MAE"], marker="o", color=color, linewidth=2.2, label=name)
ax.set(xlabel="Training paintings", ylabel="Validation MAE (years)", title="Learning curve")
ax.legend()
style(ax)
plt.show()
print(lc.round(1).to_string(index=False))
''')

md(r'''
### 5.9 Decision log

Every decision was taken on the validation set. The last column gives the paired difference behind the decision (validation MAE of the option kept minus the alternative, same paintings, 95% interval from resampling artists): an interval that contains zero means the two options were statistically tied and the choice is a coin toss.
''')

code(r'''
journal = pd.DataFrame([
    {"Step": "E1", "Question": "Transfer with the network frozen", "Result (val MAE)": f"MSE {E1['mse']:.1f} / Huber {E1['huber']:.1f} / classes {E1['cls']:.1f}",
     "Decision": "warm-start heads for fine-tuning", "Kept minus alternative [95% CI]": "-"},
    {"Step": "E2", "Question": "How much to unfreeze", "Result (val MAE)": " / ".join(f"{s} {r['val_mae']:.1f}" for s, r in E2.items()),
     "Decision": f"keep '{E2_STAGE}'", "Kept minus alternative [95% CI]": val_delta(E2[[s for s in E2 if s != E2_STAGE][0]], E2[E2_STAGE])},
    {"Step": "E3", "Question": "MSE or Huber", "Result (val MAE)": " / ".join(f"{k} {r['val_mae']:.1f}" for k, r in reg_runs.items()),
     "Decision": f"keep '{BEST_REG}'", "Kept minus alternative [95% CI]": val_delta(reg_runs[[k for k in reg_runs if k != BEST_REG][0]], reg_runs[BEST_REG])},
    {"Step": "E4", "Question": "Regression or 22 classes", "Result (val MAE)": f"{BEST_REG} {reg_runs[BEST_REG]['val_mae']:.1f} / cls {E4_cls['val_mae']:.1f}",
     "Decision": f"keep '{min(candidates, key=lambda k: candidates[k]['val_mae'])}'",
     "Kept minus alternative [95% CI]": val_delta(*sorted(candidates.values(), key=lambda r: -r["val_mae"]))},
    {"Step": "E4b", "Question": "Response to overfitting", "Result (val MAE)": " / ".join(f"{k} {r['val_mae']:.1f}" for k, (r, _) in E4b.items()),
     "Decision": f"keep '{TAG}'",
     "Kept minus alternative [95% CI]": "-" if len(E4b) < 2 else val_delta(sorted([r for r, _ in E4b.values()], key=lambda r: r["val_mae"])[1], E4b[TAG][0])},
    {"Step": "E2 check", "Question": f"Unfreezing again, with '{TAG}'", "Result (val MAE)": f"{E2_STAGE} {E4b[TAG][0]['val_mae']:.1f} / {other_stage} {E2check['val_mae']:.1f}",
     "Decision": f"final recipe '{BEST_STAGE}' + '{TAG}'",
     "Kept minus alternative [95% CI]": val_delta(E2check if BASE_RUN is not E2check else E4b[TAG][0], BASE_RUN)},
    {"Step": "E5", "Question": "Does colour cast carry the prediction", "Result (val MAE)": " / ".join(f"{a} {np.mean([r['val_mae'] for r in rs]):.1f}" for a, rs in E5.items()),
     "Decision": "tested on the test set in section 7", "Kept minus alternative [95% CI]": fmt_ci(paired_delta(ens["none"], ens["cast"], val_idx)) + " (cast - none)"},
    {"Step": "E6", "Question": "What ImageNet brings", "Result (val MAE)": f"CNN {E6['val_mae']:.1f} vs ResNet {BASE_RUN['val_mae']:.1f}",
     "Decision": "-", "Kept minus alternative [95% CI]": val_delta(E6, BASE_RUN) + " (ResNet - CNN)"},
])
journal
''')

md(r'''
### 5.10 What went wrong along the way

Not every problem showed up as a number in the decision log. These are the ones that changed the code or the data, in the order I met them:

| Problem | How it showed up | What I changed |
|---|---|---|
| Two OpenMP runtimes on macOS | The kernel died as soon as scikit-learn was imported before PyTorch | PyTorch is imported first (comment in section 1) |
| American Wing paintings missing | Their `Classification` field is empty in `MetObjects.csv` | Paintings selected on `Object Name` instead |
| Black-and-white archive photographs | Many American Wing images have zero saturation | Mean saturation below 0.05 removed (235 paintings, section 2.2) |
| Image URLs with spaces | The downloader failed on them and backed off as if it were blocked | URLs are quoted; back-off only on 403, 429 and 5xx answers |
| Cleveland API returned nothing | `+` in the query was encoded as `%2B` | Query built with `quote_via=quote` |
| Stale results reused | A smoke-test result was loaded after the split had changed | Every result file stores a signature of the split; a mismatch stops the notebook |
| Severe overfitting | About 7 years of error on training paintings against 53 on validation (E4) | E4b and the E2 check were added (sections 5.5 and 5.6) |
| An "artist" called Unknown | It appeared in the artist ranking of the first full run | Explained and excluded in section 7.3 |
''')

# ----------------------------------------------------------------------------------------------
md(r'''
## 6. The final model on the test set

The final recipe is the one chosen in section 5, without colour jitter, as an ensemble (mean prediction) of its 3 seeds. Everything in this section and the next ones uses the test set, which had not been looked at before.
''')

code(r'''
def ensemble(runs, key="test_pred"):
    return np.mean([r[key] for r in runs], axis=0)


final_pred = ensemble(E5["none"])
base = baseline_preds(test_idx)
rows = [{"Model": k, **metrics(p, test_idx)} for k, p in base.items()]
rows.append({"Model": "Frozen ResNet-50 (E1)", **metrics(head_predict(train_head(train_idx, BEST_LOSS), test_idx, BEST_LOSS), test_idx)})
rows.append({"Model": "Small CNN from scratch (E6)", **metrics(np.array(E6["test_pred"]), test_idx)})
for arm, label in (("none", "ResNet-50 final recipe"), ("cast", "ResNet-50 + cast jitter")):
    per_seed = [mae(np.array(r["test_pred"]), test_idx) for r in E5[arm]]
    rows.append({"Model": f"{label} (3-seed ensemble)", **metrics(ensemble(E5[arm]), test_idx),
                 "MAE per seed": " / ".join(f"{v:.1f}" for v in per_seed)})
table = pd.DataFrame(rows).set_index("Model")
lo, hi = cluster_bootstrap(np.abs(final_pred - y_all[test_idx]), test_idx)[1:]
print(f"final model test MAE {mae(final_pred, test_idx):.1f} years, 95% interval (artists resampled) [{lo:.1f}, {hi:.1f}]")
label_floor = (meta.loc[test_idx, "span"] / 4).mean()
print(f"label noise floor: even a perfect model would be {label_floor:.1f} years off on average "
      f"(true year uniform within each recorded range)")
table.style.format({c: "{:.2f}" for c in ["MAE", "RMSE", "sd(pred)/sd(true)", "slope", "within-century r"]}
                   | {"within 10 y": "{:.0%}", "within 25 y": "{:.0%}"}, na_rep="-")
''')

code(r'''
t = meta.loc[test_idx].copy()
t["pred"] = final_pred
t["err"] = t["pred"] - t["year"]
t["century"] = (t["year"] // 100 * 100).astype(int)
fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
axes[0].scatter(t["year"], t["pred"], s=10, alpha=0.6, color=PURPLE)
axes[0].plot([1400, 1930], [1400, 1930], color=PINK, linewidth=2)
axes[0].set(xlabel="Recorded year", ylabel="Predicted year", title="Predicted vs recorded (test)")
by_c = t.groupby("century")["err"].agg(lambda e: np.abs(e).mean())
axes[1].bar(by_c.index.astype(str), by_c.values, color=PINK)
axes[1].set(xlabel="Century", ylabel="MAE (years)", title="Error by century")
by_c2 = t.groupby("century")["err"].mean()
axes[2].bar(by_c2.index.astype(str), by_c2.values, color=PURPLE)
axes[2].axhline(0, color=GREY)
axes[2].set(xlabel="Century", ylabel="Mean signed error (years)", title="Bias by century (+ = predicted too late)")
for ax in axes:
    style(ax)
plt.tight_layout()
plt.savefig(FIG_DIR / "fig_pred_vs_true.png", dpi=200, bbox_inches="tight")
plt.show()
print(t.groupby("Department")["err"].agg(MAE=lambda e: np.abs(e).mean(), bias="mean", n="size").round(1).to_string())
narrow = t["span"] <= 10
print(f"\nMAE on paintings dated within 10 years: {np.abs(t.loc[narrow, 'err']).mean():.1f} (n={narrow.sum()}); "
      f"wider ranges: {np.abs(t.loc[~narrow, 'err']).mean():.1f} (n={(~narrow).sum()})")
overlap = t["year"].between(1750, 1900)
print(t[overlap].groupby("Department")["err"].agg(MAE=lambda e: np.abs(e).mean(), bias="mean", n="size")
      .round(1).rename_axis("1750-1900 only").to_string())
''')

code(r'''
order = t["err"].abs().sort_values()
fig, axes = plt.subplots(2, 6, figsize=(16, 6.5))
for row, ids, title in ((0, order.index[:6], "best"), (1, order.index[-6:], "worst")):
    for ax, i in zip(axes[row], ids):
        ax.imshow(X_all[i].permute(1, 2, 0).numpy())
        ax.set_title(f"{title}: true {int(t.loc[i, 'year'])}, pred {int(t.loc[i, 'pred'])}", fontsize=8)
        ax.axis("off")
plt.suptitle("Best and worst test predictions")
plt.tight_layout()
plt.show()
''')

md(r'''
### 6.1 Does the model know when it is wrong?

For an auditor, a model that says "I am not sure" when it is wrong is far more usable than one that is equally confident everywhere. With a classification head, the spread of the predicted distribution over the 22 bins (its standard deviation, in years) is the model's own uncertainty. I check three things on the test set: whether a larger spread goes with a larger error (rank correlation), how often the recorded year falls within one and two spreads of the prediction (a calibrated model would cover about 68% and 95% if the distribution were normal), and how much the error drops if the model only dates the paintings it is most sure about.
''')

code(r'''
if BEST_LOSS in CLASS_LOSSES:
    from scipy.stats import spearmanr
    outs = [predict(m, test_idx, BEST_LOSS, spread=True) for m in (load_model(r) for r in E5["none"])]
    spread = np.mean([o[1] for o in outs], 0)
    err = np.abs(final_pred - y_all[test_idx])
    rho = spearmanr(spread, err)
    print(f"rank correlation between predicted spread and absolute error: {rho.statistic:.2f} (p = {rho.pvalue:.1e})")
    print(f"recorded year within 1 spread: {(err <= spread).mean():.0%}, within 2 spreads: {(err <= 2 * spread).mean():.0%}")
    order_sp = np.argsort(spread)
    sel = []
    for keep in (0.25, 0.5, 0.75, 1.0):
        k = order_sp[:max(1, round(len(order_sp) * keep))]
        m_, lo_, hi_ = cluster_bootstrap(err[k], test_idx[k])
        sel.append({"Paintings dated (most confident first)": f"{keep:.0%} (n={len(k)})", "MAE (years)": f"{m_:.1f} [{lo_:.1f}, {hi_:.1f}]",
                    "Median spread": f"{np.median(spread[k]):.0f}"})
    print(pd.DataFrame(sel).to_string(index=False))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].scatter(spread, err, s=8, alpha=0.5, color=PURPLE)
    axes[0].set(xlabel="Predicted spread (years)", ylabel="Absolute error (years)", title="Uncertainty vs error (test)")
    fr = np.linspace(0.05, 1, 40)
    axes[1].plot(fr * 100, [err[order_sp[:max(1, round(len(err) * f))]].mean() for f in fr], color=PINK, linewidth=2.4)
    axes[1].set(xlabel="% of test paintings dated (most confident first)", ylabel="MAE (years)", title="Dating only when confident")
    for ax in axes:
        style(ax)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig_uncertainty.png", dpi=200, bbox_inches="tight")
    plt.show()
else:
    print("the final model is a regression: no predicted distribution, this check does not apply")
''')

# ----------------------------------------------------------------------------------------------
md(r'''
## 7. Using the model: what is the date read from?

### 7.1 Removing one cue at a time from the test images (no retraining)

Each test image is modified to remove one kind of evidence, and I measure how much the error rises. Any modification moves the image away from what the network saw in training and can raise the error on its own, so each cue removal is paired with a **placebo** of comparable size that should not matter for dating:

| Modification | What it removes | Placebo |
|---|---|---|
| Mean `b*` set to the training mean | Global yellowing (varnish, old photograph) | Mean `a*` shifted by the same amount (green-magenta axis) |
| Grayscale (`a* = b* = 0`) | All colour, palette included | - |
| Gaussian blur (sigma 2 px) | Fine surface detail (at 224 px one pixel is several mm of canvas, so this is not the cracks themselves) | Lightness `L*` raised by 5% |
| Quadrants swapped (2x2) and rotation by 180° | Composition, upright layout | Horizontal flip |

All differences are paired (same paintings) with 95% intervals from the artist-level bootstrap. The colour-cast cue is also tested on the model trained **with** cast jitter: if that model barely reacts to `b*` centring while the base model does, the base model was using the cast.
''')

code(r'''
def shift_lab(x, dL=0.0, da=None, db=None, scale_L=1.0):
    lab = rgb_to_lab(x)
    lab[:, 0] = lab[:, 0] * scale_L + dL
    if da is not None:
        lab[:, 1] = lab[:, 1] + da.view(-1, 1, 1)
    if db is not None:
        lab[:, 2] = lab[:, 2] + db.view(-1, 1, 1)
    return lab_to_rgb(lab)


def b_centre(x):
    mean_b = rgb_to_lab(x)[:, 2].mean((1, 2))
    return shift_lab(x, db=B_MEAN - mean_b)


def a_placebo(x):
    # same size of shift as b_centre, on the green-magenta axis instead
    mean_b = rgb_to_lab(x)[:, 2].mean((1, 2))
    return shift_lab(x, da=(B_MEAN - mean_b).abs())


def grayscale(x):
    lab = rgb_to_lab(x)
    lab[:, 1:] = 0
    return lab_to_rgb(lab)


def quadrants(x):
    h = x.shape[-1] // 2
    q = [x[..., :h, :h], x[..., :h, h:], x[..., h:, :h], x[..., h:, h:]]
    return torch.cat([torch.cat([q[3], q[2]], -1), torch.cat([q[1], q[0]], -1)], -2)


TRANSFORMS = {
    "b* centred (no yellowing)": b_centre,
    "placebo: a* shifted": a_placebo,
    "grayscale": grayscale,
    "blur (fine detail)": lambda x: TF.gaussian_blur(x, kernel_size=13, sigma=2.0),
    "placebo: L* +5%": lambda x: shift_lab(x, scale_L=1.05),
    "quadrants swapped": quadrants,
    "rotated 180°": lambda x: x.flip(-1).flip(-2),
    "placebo: horizontal flip": lambda x: x.flip(-1),
}

cf_models = {"base": [load_model(r) for r in E5["none"]], "cast jitter": [load_model(r) for r in E5["cast"]]}
cf_rows, cf_preds = [], {}
for name, models in cf_models.items():
    orig = np.mean([predict(m, test_idx, BEST_LOSS) for m in models], 0)
    err0 = np.abs(orig - y_all[test_idx])
    cf_preds[(name, "original")] = orig
    for tname, fn in TRANSFORMS.items():
        p = np.mean([predict(m, test_idx, BEST_LOSS, transform=fn) for m in models], 0)
        cf_preds[(name, tname)] = p
        d = np.abs(p - y_all[test_idx]) - err0
        euro = (meta.loc[test_idx, "Department"] != "The American Wing").to_numpy()
        cf_rows.append({"Model": name, "Modification": tname, "MAE change (years) [95% CI]": fmt_ci(cluster_bootstrap(d, test_idx)),
                        "European only": fmt_ci(cluster_bootstrap(d[euro], test_idx[euro])),
                        "Mean shift of prediction": f"{(p - orig).mean():+.1f}"})
del cf_models
gc.collect()
cf = pd.DataFrame(cf_rows)
cf
''')

code(r'''
fig, ax = plt.subplots(figsize=(9, 4.5))
names = list(TRANSFORMS)
for k, (model_name, color) in enumerate((("base", PINK), ("cast jitter", PURPLE))):
    vals = []
    for tname in names:
        d = np.abs(cf_preds[(model_name, tname)] - y_all[test_idx]) - np.abs(cf_preds[(model_name, "original")] - y_all[test_idx])
        vals.append(cluster_bootstrap(d, test_idx))
    m = np.array([v[0] for v in vals])
    err = np.array([[v[0] - v[1] for v in vals], [v[2] - v[0] for v in vals]])
    ax.barh(np.arange(len(names)) + k * 0.4, m, height=0.38, xerr=err, color=color, label=f"model: {model_name}", capsize=3)
ax.set_yticks(np.arange(len(names)) + 0.2, names)
ax.axvline(0, color=GREY)
ax.invert_yaxis()
ax.set(xlabel="Change in test MAE (years), 95% interval", title="How much each cue matters")
ax.legend()
style(ax)
plt.tight_layout()
plt.savefig(FIG_DIR / "fig_counterfactuals.png", dpi=200, bbox_inches="tight")
plt.show()
''')

md(r'''
### 7.2 Can artificial aging fool the model?

I age test paintings artificially and measure how far the predicted year moves (mean **signed** shift, in years; negative = the model now thinks the painting is older). Three intensities of yellow tint (+0.5, +1 and +1.5 standard deviations of the mean `b*` across training paintings), a lower contrast, synthetic cracks, and the three together.

There is a trap here: a model shown a strange image tends to fall back towards the average year (about the 18th century). For 19th-century paintings that also means "older", whatever the cue. Two controls separate the two effects:

- the **opposite tint** (bluer instead of yellower) on the same paintings: falling back to the mean moves both tints the same way, a learned "yellow = old" moves them in opposite directions;
- the **same aging on 15th-16th century paintings**: there, falling back to the mean would make them look *younger*, while a learned aging cue still makes them look older.
''')

code(r'''
def cracks(x, density=220, seed=0):
    # thin dark lines on the edges of a random Voronoi pattern, a rough imitation of craquelure
    n, _, h, w = x.shape
    g = torch.Generator().manual_seed(seed)
    pts = torch.rand(density, 2, generator=g).to(x.device) * torch.tensor([h, w], device=x.device)
    yy, xx = torch.meshgrid(torch.arange(h, device=x.device), torch.arange(w, device=x.device), indexing="ij")
    d = ((torch.stack([yy, xx], -1).float().view(-1, 1, 2) - pts.view(1, -1, 2)) ** 2).sum(-1).sqrt()
    two = d.topk(2, largest=False).values
    mask = ((two[:, 1] - two[:, 0]) < 0.8).float().view(1, 1, h, w)
    lab = rgb_to_lab(x)
    lab[:, 0:1] = lab[:, 0:1] - 15 * mask
    return lab_to_rgb(lab)


def contrast(x, k=0.8):
    lab = rgb_to_lab(x)
    m = lab[:, 0].mean((1, 2), keepdim=True)
    lab[:, 0] = m + (lab[:, 0] - m) * k
    return lab_to_rgb(lab)


def tint(sd):
    return lambda x: shift_lab(x, db=torch.full((x.shape[0],), sd * B_SD, device=x.device))


AGING = {
    "yellow +0.5 sd": tint(0.5), "yellow +1 sd": tint(1.0), "yellow +1.5 sd": tint(1.5),
    "control: blue -1 sd": tint(-1.0),
    "contrast -20%": contrast, "cracks": cracks,
    "all three (+1 sd)": lambda x: cracks(contrast(tint(1.0)(x))),
}
GROUPS = {"19th century (1800-1930)": test_idx[y_all[test_idx] >= 1800],
          "15th-16th century (1400-1599)": test_idx[y_all[test_idx] < 1600]}

age_models = [load_model(r) for r in E5["none"]]
age_rows = []
for gname, idx in GROUPS.items():
    if len(idx) == 0:
        continue
    orig = np.mean([predict(m, idx, BEST_LOSS) for m in age_models], 0)
    for aname, fn in AGING.items():
        p = np.mean([predict(m, idx, BEST_LOSS, transform=fn) for m in age_models], 0)
        age_rows.append({"Paintings": f"{gname} (n={len(idx)})", "Aging": aname,
                         "Mean shift of predicted year [95% CI]": fmt_ci(cluster_bootstrap(p - orig, idx))})
pd.DataFrame(age_rows)
''')

code(r'''
idx = GROUPS["19th century (1800-1930)"][:1] if len(GROUPS["19th century (1800-1930)"]) else test_idx[:1]
x0 = batch_images(idx)
fig, axes = plt.subplots(1, 5, figsize=(15, 3.6))
for ax, (name, fn) in zip(axes, [("original", lambda x: x), ("yellow +1.5 sd", AGING["yellow +1.5 sd"]),
                                 ("control: blue -1 sd", AGING["control: blue -1 sd"]), ("cracks", cracks),
                                 ("all three", AGING["all three (+1 sd)"])]):
    with torch.no_grad():
        xi = fn(x0)
        p = np.mean([to_years(m(normalize(xi)), BEST_LOSS).item() for m in age_models])
    ax.imshow(xi[0].permute(1, 2, 0).cpu().numpy())
    ax.set_title(f"{name}\npredicted {p:.0f}", fontsize=9)
    ax.axis("off")
plt.suptitle(f"One test painting (recorded {int(y_all[idx[0]])}) under artificial aging")
plt.tight_layout()
plt.savefig(FIG_DIR / "fig_aging_example.png", dpi=200, bbox_inches="tight")
plt.show()
del age_models
_ = gc.collect()
''')

md(r'''
### 7.3 Which artists look ahead of, or behind, their time?

With 5-fold cross-validation grouped by artist, every painting by a known artist gets a prediction from a model that never saw any work by that artist (unknown artists are only ever used for training). The model is the final recipe, retrained in each fold for the number of epochs that was best in section 5, without early stopping (there is no separate validation set inside a fold).

A raw average of (predicted - recorded) per artist would be misleading: a model that falls back towards the average year makes every early artist look "modern" and every late artist look "old-fashioned". So I first remove, from each residual, the average residual of paintings of the same period (a cubic curve of the residual against the year, fitted on all out-of-fold predictions). The adjusted residual answers: does this painting look more modern **than other paintings of the same decade**? Artists with at least 5 paintings are ranked, with their mean `b*` next to it (is "looking modern" just "looking less yellow"?).

One correction found while reading the first full run: 9 paintings credited to "Unknown" or "Unknown Artist" carry the Getty ULAN record 500125274, which is the ULAN entry for *anonymous*. Because the artist groups are built from ULAN identifiers, the filter of section 2.1 treated them as one known artist. All 8 that survive the black-and-white filter happen to be in the training split, so validation and test are untouched; in the cross-validation below they form one group (all in the same fold), which leaks nothing. They are simply left out of the artist ranking, where "Unknown" is not an artist. Fixing the rule at the source would change the split and every trained model for 8 paintings out of 2,615, so I document it instead.
''')

code(r'''
CV_MODE = os.environ.get("PROJ_CV_MODE", "finetune")  # "frozen" uses the linear head only (seconds)
known = meta.index[(~meta["artist_unknown"]) & (meta["split"] != "removed")].to_numpy()
unknown = meta.index[meta["artist_unknown"]].to_numpy()
gkf = GroupKFold(n_splits=2 if SMOKE else 5)
oof = np.full(len(meta), np.nan)
cv_epochs = BASE_RUN["best_epoch"]
for k, (tr_pos, te_pos) in enumerate(gkf.split(known, groups=meta.loc[known, "artist_group"])):
    tr_k, te_k = np.concatenate([known[tr_pos], unknown]), known[te_pos]
    assert not set(meta.loc[tr_k, "artist_group"]) & set(meta.loc[te_k, "artist_group"])
    if CV_MODE == "frozen":
        oof[te_k] = head_predict(train_head(tr_k, BEST_LOSS), te_k, BEST_LOSS)
    else:
        r = run_experiment(f"CV_{BEST_STAGE}_{TAG}_fold{k}", train_model, stage=BEST_STAGE,
                           epochs=n_epochs(cv_epochs), seed=0, tr_idx=tr_k, va_idx=np.array([], dtype=int),
                           eval_test=False, save_ckpt=False, extra_eval=te_k, **RECIPE)
        oof[r["extra_idx"]] = r["extra_pred"]
cvd = meta.loc[known].copy()
cvd["pred"] = oof[known]
cvd["resid"] = cvd["pred"] - cvd["year"]
coef = np.polyfit(cvd["year"], cvd["resid"], 3)
cvd["resid_adj"] = cvd["resid"] - np.polyval(coef, cvd["year"])
print(f"out-of-fold MAE ({CV_MODE}): {np.abs(cvd['resid']).mean():.1f} years on {len(cvd)} paintings")

fig, ax = plt.subplots(figsize=(7, 4))
ax.scatter(cvd["year"], cvd["resid"], s=6, alpha=0.35, color=PURPLE)
yy = np.linspace(1400, 1930, 200)
ax.plot(yy, np.polyval(coef, yy), color=PINK, linewidth=2.5, label="average residual of the period")
ax.axhline(0, color=GREY)
ax.set(xlabel="Recorded year", ylabel="Predicted - recorded (years)", title="Out-of-fold residuals: pull towards the mean")
ax.legend()
style(ax)
plt.show()

art = cvd.groupby("artist_group").agg(artist=("Artist Display Name", lambda s: s.str.split("|").str[0].mode()[0]),
                                      paintings=("year", "size"), years=("year", lambda y: f"{int(y.min())}-{int(y.max())}"),
                                      adjusted_residual=("resid_adj", "mean"), raw_residual=("resid", "mean"),
                                      mean_b=("b_mean", "mean"))
ANONYMOUS_ULAN = "ulan:500125274"  # Getty ULAN record for "anonymous": not an artist
art = art[(art["paintings"] >= 5) & (art.index != ANONYMOUS_ULAN)].sort_values("adjusted_residual")
print("Looks OLDER than its period (most negative adjusted residual):")
print(art.head(8).round(1).to_string(index=False))
print("\nLooks MORE MODERN than its period:")
print(art.tail(8).round(1).to_string(index=False))
print(f"\ncorrelation between artist mean b* and adjusted residual: {np.corrcoef(art['mean_b'], art['adjusted_residual'])[0, 1]:.2f}")
''')

md(r'''
### 7.4 Paintings from another museum (Cleveland), never used for training

A model that learned how The Met photographs its paintings (lighting, colour profile, the age of the photograph) could fail on another museum's photographs even when the paintings are similar. The Cleveland Museum of Art publishes its paintings under CC0 with an API (https://openaccess-api.clevelandart.org). `download_cleveland.py` takes its European and American paintings with the same filters as the Met selection (1400-1930, date range of 50 years or less) and the same image preprocessing. These paintings were **never** used for training or for any decision; they are only predicted here.

If the error is similar to the Met test set at the same centuries, the model reads something about the paintings; if it is much worse, part of what it learned is specific to The Met's photographs. The mean `b*` of the two museums' photographs is compared too, and the effect of `b*` centring is measured again on Cleveland.
''')

code(r'''
cma_csv = DATA_DIR / "cleveland.csv"
CMA_DIR = PROJECT_DIR / "images_cleveland"
if not cma_csv.exists():
    print("data/cleveland.csv not found: run download_cleveland.py to reproduce this section")
else:
    cma = pd.read_csv(cma_csv)
    cma = cma[[(CMA_DIR / f"{i}.png").exists() for i in cma["cma_id"]]].reset_index(drop=True)
    if SMOKE:
        cma = cma.head(60)
    X_cma = torch.from_numpy(np.stack([load_square(CMA_DIR / f"{i}.png")[0] for i in cma["cma_id"]])).permute(0, 3, 1, 2).contiguous()
    xc = X_cma.float() / 255
    sat = ((xc.max(1).values - xc.min(1).values) / xc.max(1).values.clamp(min=1e-6)).mean((1, 2)).numpy()
    keep_c = sat >= 0.05
    cma, X_cma = cma[keep_c].reset_index(drop=True), X_cma[torch.from_numpy(keep_c)]
    print(f"Cleveland: {len(cma)} colour images kept ({int((~keep_c).sum())} black-and-white dropped)")
    print(cma["department"].value_counts().to_string())

    @torch.no_grad()
    def predict_tensor(model, X_u8, transform=None, batch_size=64):
        model.eval()
        out = []
        for s in range(0, len(X_u8), batch_size):
            xb = X_u8[s:s + batch_size].to(DEVICE).float()[:, :, OFF:OFF + IMG, OFF:OFF + IMG] / 255
            if transform is not None:
                xb = transform(xb)
            out.append(to_years(model(normalize(xb)), BEST_LOSS).cpu())
        return torch.cat(out).numpy()

    cma_models = [load_model(r) for r in E5["none"]]
    cma["pred"] = np.mean([predict_tensor(m, X_cma) for m in cma_models], 0)
    cma["pred_bc"] = np.mean([predict_tensor(m, X_cma, transform=b_centre) for m in cma_models], 0)
    del cma_models
    cma["err"] = cma["pred"] - cma["year"]
    cma["century"] = (cma["year"] // 100 * 100).astype(int)
    lab_c = torch.cat([rgb_to_lab(X_cma[s:s + 128, :, OFF:OFF + IMG, OFF:OFF + IMG].float() / 255).mean((2, 3))
                       for s in range(0, len(X_cma), 128)]).numpy()
    cma["b_mean"] = lab_c[:, 2]

    comp = pd.DataFrame({
        "Met test MAE": t.groupby("century")["err"].apply(lambda e: np.abs(e).mean()),
        "Cleveland MAE": cma.groupby("century")["err"].apply(lambda e: np.abs(e).mean()),
        "Met test bias": t.groupby("century")["err"].mean(),
        "Cleveland bias": cma.groupby("century")["err"].mean(),
        "Met mean b*": meta.loc[test_idx].groupby((meta.loc[test_idx, "year"] // 100 * 100).astype(int))["b_mean"].mean(),
        "Cleveland mean b*": cma.groupby("century")["b_mean"].mean(),
        "Cleveland n": cma.groupby("century").size(),
    }).round(1)
    print(f"\nCleveland MAE {np.abs(cma['err']).mean():.1f} years (n={len(cma)}) vs Met test {np.abs(t['err']).mean():.1f}")
    print(f"b* centring on Cleveland: MAE {np.abs(cma['pred_bc'] - cma['year']).mean():.1f} "
          f"(change {np.abs(cma['pred_bc'] - cma['year']).mean() - np.abs(cma['err']).mean():+.1f})")
    print(comp.to_string())
''')

md(r'''
### 7.5 Where does the model look? (Grad-CAM)

Grad-CAM weights the last convolutional block's feature maps by the gradient of the predicted year, which shows which regions push the prediction **later** (top row) or **earlier** (bottom row). It is shown for a few test paintings, before and after the artificial aging of section 7.2. It is a qualitative check, not a measurement.
''')

code(r'''
def gradcam(model, x):
    # x: one normalized image (1, 3, 224, 224). Returns maps pushing the year later / earlier, and the prediction.
    acts = {}
    hook = model.layer4.register_forward_hook(lambda m, i, o: acts.__setitem__("a", o))
    model.eval()
    with torch.enable_grad():
        out = to_years(model(x), BEST_LOSS)
        a = acts["a"]
        g = torch.autograd.grad(out.sum(), a)[0]
    hook.remove()
    cam = (g.mean((2, 3), keepdim=True) * a).sum(1, keepdim=True)
    maps = []
    for c in (F.relu(cam), F.relu(-cam)):
        c = F.interpolate(c, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        maps.append((c / (c.max() + 1e-8)).detach().cpu().numpy())
    return maps, out.item()


cam_model = load_model(E5["none"][0])
show = np.random.default_rng(3).choice(test_idx, size=min(3, len(test_idx)), replace=False)
aged = AGING["all three (+1 sd)"]
fig, axes = plt.subplots(3, 2 * len(show), figsize=(4.2 * len(show), 7.0))
for k, i in enumerate(show):
    for v, (vname, fn) in enumerate((("original", lambda x: x), ("aged", aged))):
        with torch.no_grad():
            xi = fn(batch_images(np.array([i])))
        (later, earlier), p = gradcam(cam_model, normalize(xi))
        col = 2 * k + v
        img = xi[0].permute(1, 2, 0).cpu().numpy()
        axes[0, col].imshow(img)
        axes[0, col].set_title(f"{vname}: true {int(y_all[i])}, pred {p:.0f}", fontsize=8)
        for row, cmap_, mp in ((1, "Reds", later), (2, "Blues", earlier)):
            axes[row, col].imshow(img)
            axes[row, col].imshow(mp, cmap=cmap_, alpha=0.55)
for ax in axes.ravel():
    ax.axis("off")
axes[1, 0].text(-0.08, 0.5, "pushes later", transform=axes[1, 0].transAxes, rotation=90, va="center", color=PINK)
axes[2, 0].text(-0.08, 0.5, "pushes earlier", transform=axes[2, 0].transAxes, rotation=90, va="center", color=PURPLE)
plt.tight_layout()
plt.savefig(FIG_DIR / "fig_gradcam.png", dpi=200, bbox_inches="tight")
plt.show()
del cam_model
''')

# ----------------------------------------------------------------------------------------------
md(r'''
## 8. Discussion

### 8.1 How good is the model, and how far to trust that number

The final model (ResNet-50, `layer4` unfrozen, 22 bins with soft ordinal labels, mean of 3 seeds) dates a test painting by an artist it has never seen with a mean absolute error of **58.4 years** (95% interval from resampling artists: 48.8 to 68.7). Guessing the mean year gives 131.8, and the department mean 108.5. One painting in five is dated within 10 years and two in five within 25 years. The labels are not what limits it: even a perfect model would be off by 1.8 years on average, because the recorded dates are ranges.

The validation MAE (48.9) is lower than the test MAE, and I do not read that gap as a failure. The validation set was used for about ten decisions, so it is optimistic by construction, and because the split is by artist the test set is a different set of 162 artists. The most stable estimate is the 5-fold cross-validation by artist: **51.8 years** out of fold on 2,531 paintings, inside the test interval. I report the test number as the headline and the cross-validation as the check.

The errors are not symmetric in time. The slope of predicted on recorded year is 0.67, so the model pulls dates towards the middle: 15th-century paintings are dated 57 years too late on average and 19th-century paintings 64 years too early. The 19th-century bias is strongest in the American Wing (mean signed error -55 years on its 1750-1900 paintings).

**Overfitting** is the main training problem, and it does not go away. Every fine-tuned run reaches about 5 years of error on its own training paintings against about 49 on validation. Soft ordinal labels were the only remedy that helped: 4.0 years better than plain classification (paired interval 0.6 to 7.7), with a slightly smaller gap. Stronger dropout and weight decay changed nothing (+0.3, interval -1.0 to +1.6). The learning curve says why: with 25%, 50% and 100% of the training paintings the validation MAE goes 62.2, 56.8, 48.9, with no plateau. The model is short of artists, not of capacity. That answers the question I asked when planning: more paintings would help, and the Cleveland collection used in section 7.4 is the obvious next source of training data.

**Transfer** is worth a lot. The same recipe on a small CNN trained from scratch ends 18.3 years worse on validation (interval 10.5 to 25.4) and 73.0 on test, no better than the frozen ResNet-50 with a linear head (71.4). Fine-tuning the last block is what brings the error down to 58.4. Some of the choices along the way were statistical ties, and the decision log says so: `layer4` against `full` (both with MSE and with soft labels), MSE against Huber, and soft labels with or without extra regularization.

### 8.2 Style or varnish?

The shortcut was barely available in the first place: across training paintings, the mean `b*` (yellowness) correlates with the year at only -0.11. The model does not use it.

- **Removing the cast does nothing.** Centring `b*` on the test images moves the MAE by -0.9 years (interval -2.7 to +1.0), the same order as its placebo (+0.7). Training with random cast jitter did not change validation (-0.6, interval -2.4 to +0.9) or test (59.0 against 58.4). If the base model leaned on the cast, centring would have hurt it, or jitter would have changed it. Neither happened.
- **What the model does use is style.** Blurring the fine detail raises the error by 25.7 years (interval 9.8 to 43.8), removing colour by 20.2 (1.4 to 41.8; 35.5 on European paintings alone), and swapping the quadrants by 7.8 (2.3 to 13.8). Every placebo stays within one year. At 224 pixels one pixel covers several millimetres of canvas, so the blur removes brushwork and drawing, not cracks.
- **Artificial aging does not make a painting look older.** On 19th-century paintings a yellow tint moves the predicted year by -4.5 years at most and the opposite blue tint by +17.1. Opposite directions mean there is a warm/cool association with period, but it is small and does not grow with the tint (+1.5 sd gives -2.1, interval including zero). On 15th-16th century paintings, yellow makes them look *younger* (+4.8, +11.5, +19.3 years for the three intensities) and so does blue (+5.2): that is the fallback to the mean described in section 7.2, not an aging cue. Synthetic cracks push the date *later* (+17.5 years on 19th-century paintings, +91.1 on early ones), and the three effects together by +31.5 and +166.8. The Grad-CAM figure shows a 1665 Dutch landscape predicted 1719, and 1860 once aged.

My reading: the network treats unfamiliar surface texture as late texture. 44% of the training paintings are from the 19th century, the period of visible brushwork, and grayscale or blurred images are also shifted later (+52 and +46 years on average). For an auditor the practical consequence is reassuring in one direction and not in the other. Faking age with tint and cracks would not fool this model into an older date, but a degraded photograph of a genuinely old painting would be dated too late. The caveat is that my cracks are a crude Voronoi overlay, not real craquelure.

The per-artist residuals point the same way. Once the pull towards the mean is removed, an artist's mean `b*` says nothing about whether the model finds them ahead of or behind their time (correlation -0.05). The artists dated older than their decade include Puvis de Chavannes, Gauguin, Elihu Vedder and Benjamin West, painters who deliberately looked back to older models (flat fresco-like murals, "primitive" forms, neoclassical history painting). The ones dated more modern include Pieter de Hooch, Claude Lorrain, Aelbert Cuyp, Rubens and van Dyck, whose light and loose handling 19th-century painters admired and imitated. That art-historical reading is mine, and the ranking is noisy (5 to 19 paintings per artist), but it is a style story, not a varnish story.

**Another museum.** On 831 Cleveland paintings, never used for any training or decision, the MAE is 56.6 years against 58.4 on the Met test set. A model that had learned The Met's photographs would have lost accuracy there. Centring `b*` on Cleveland changes the MAE by +1.4 years. The same pull towards the mean appears per century, and the 20th-century Cleveland paintings are dated worst (86.4 years), which is expected since only 2% of the training paintings are from after 1900.

### 8.3 Does the model know when it is wrong?

Yes, usefully. The spread of the predicted bin distribution has a rank correlation of 0.62 with the absolute error. The recorded year falls within one spread of the prediction 78% of the time and within two spreads 95% of the time, close to what a well-calibrated Gaussian would give (68% and 95%). Dating only the 25% of test paintings the model is most sure about gives an MAE of 22.7 years (16.3 to 31.7), against 58.4 for all of them. As a screening tool it should report its spread with every date and refer the uncertain half to a person.

### 8.4 Limitations

- One museum for training (2,615 colour photographs of paintings, 1,182 artist groups), European and American paintings from 1400 to 1930, and only 35 of the 2,850 selected paintings tagged as by women. Nothing here says how the model would date other traditions.
- The recorded dates are curators' estimates (39% exact, median range of 3 years), and the model learns those estimates.
- The validation set served about ten decisions, and several of them were ties. The test set and the Cleveland paintings were only used at the end.
- The aging is synthetic. The proper test would be photographs of the same painting before and after cleaning.
- Grad-CAM maps are qualitative and show a few paintings.
- Nine paintings with the ULAN record for "anonymous" were grouped as one artist (section 7.3). They all sat in the training split, so no score is affected.

### 8.5 What I would do next

Train on the Met and Cleveland together (the learning curve has not flattened), validate on a third museum, and use higher-resolution crops so that brushwork is seen at its real scale. To settle the varnish question for good, I would collect pairs of photographs of the same paintings before and after restoration.
''')

md(r'''
## 9. Summary of results

- **Accuracy.** Test MAE 58.4 years (95% interval 48.8 to 68.7) on artists never seen in training, against 131.8 for the mean-year baseline. Cross-validated by artist: 51.8 years. 20% of paintings dated within 10 years, 41% within 25.
- **Recipe.** ResNet-50 pre-trained on ImageNet with its last block fine-tuned, 22 bins of 25 years with soft ordinal labels, 3-seed ensemble. Classification beat regression by 12.4 years on validation (interval 6.1 to 18.3) and soft labels added 4.0 (0.6 to 7.7). The same recipe trained from scratch is 18 years worse.
- **Overfitting.** About 5 years of error on training paintings against about 49 on validation. Regularization did not help; more artists would (no plateau on the learning curve).
- **Style, not varnish.** Removing the yellow cast changes nothing (-0.9 years, interval -2.7 to +1.0), and training with colour-cast jitter changes nothing either. Removing fine detail (+25.7), colour (+20.2) or composition (+7.8) does. Artificial yellowing and cracks make paintings look *younger*, not older.
- **Generalization.** 56.6 years on 831 paintings from the Cleveland Museum of Art, never used for training.
- **Uncertainty.** The model's own spread tracks its error (rank correlation 0.62). On the 25% of paintings it is surest about, the MAE is 22.7 years.
''')

nb = new_notebook(cells=cells, metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                         "language_info": {"name": "python"}})
nbformat.write(nb, OUT)
print(f"wrote {OUT} ({len(cells)} cells)")
