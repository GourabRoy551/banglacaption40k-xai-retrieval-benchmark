"""
Notebook section 1: Environment Setup & Library Installation

Generated from banglacaption40k-xai-retrieval-benchmark.ipynb. Run from the repository root.
Notebook-only shell and magic commands are preserved as comments.
"""

# %% Notebook cell 2
# ── Cell 1.1: Install Required Libraries ──────────────────────────────────────
# Installing all necessary packages for the full experiment pipeline.
# tqdm is explicitly ensured in every cell that has loops.

# NOTE: Notebook-only command commented during export: !pip install -q transformers==4.40.0
# NOTE: Notebook-only command commented during export: !pip install -q sentence-transformers0
# NOTE: Notebook-only command commented during export: !pip install -q ftfy regex tqdm
# NOTE: Notebook-only command commented during export: !pip install -q open_clip_torch

print("✅ Installation complete.")

# %% Notebook cell 4
# ── Cell 1.2: Imports, Seeds & Output Directory Setup ─────────────────────────
# This cell imports all libraries we'll need across the entire pipeline,
# sets random seeds for full reproducibility, and creates the output
# folder structure where all figures, tables, and models will be saved.

import os
import random
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from PIL import Image
from tqdm import tqdm
import warnings
import json
import csv
from datetime import datetime

warnings.filterwarnings("ignore")

# ── 1. Set Random Seeds for Reproducibility ───────────────────────────────────
SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

print(f"✅ Random seed set to {SEED}")

# ── 2. Device Configuration ───────────────────────────────────────────────────
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"✅ Device: {DEVICE}")
if DEVICE == "cuda":
    print(f"   GPU: {torch.cuda.get_device_name(0)}")
    print(f"   VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")

# ── 3. Define All Paths ────────────────────────────────────────────────────────
# Input paths (Kaggle dataset)
DATASET_ROOT   = os.getenv("DATASET_ROOT", "/kaggle/input/banglacaption20k")
CSV_PATH       = os.path.join(DATASET_ROOT, "captions.csv")
IMAGE_ROOT     = DATASET_ROOT   # image_path in CSV is relative to this

# Output paths (all results saved here)
OUTPUT_ROOT    = os.getenv("OUTPUT_ROOT", "/kaggle/working/outputs")
DIR_FIGURES    = os.path.join(OUTPUT_ROOT, "figures")
DIR_TABLES     = os.path.join(OUTPUT_ROOT, "tables")
DIR_SPLITS     = os.path.join(OUTPUT_ROOT, "splits")
DIR_EMBEDDINGS = os.path.join(OUTPUT_ROOT, "embeddings")
DIR_MODELS     = os.path.join(OUTPUT_ROOT, "models")
DIR_PAPER      = os.path.join(OUTPUT_ROOT, "paper_ready")
DIR_XAI        = os.path.join(OUTPUT_ROOT, "figures/xai_heatmaps")
DIR_ERRORS     = os.path.join(OUTPUT_ROOT, "figures/error_analysis")

ALL_DIRS = [
    DIR_FIGURES, DIR_TABLES, DIR_SPLITS,
    DIR_EMBEDDINGS, DIR_MODELS, DIR_PAPER,
    DIR_XAI, DIR_ERRORS
]

# ── 4. Create Output Directories ──────────────────────────────────────────────
for d in tqdm(ALL_DIRS, desc="Creating output directories"):
    os.makedirs(d, exist_ok=True)

print("\n📁 Output directory structure created:")
for d in ALL_DIRS:
    print(f"   {d}")

# ── 5. Save Setup Log ─────────────────────────────────────────────────────────
# Records environment info for reproducibility section of the paper
setup_log = {
    "timestamp"       : datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    "seed"            : SEED,
    "device"          : DEVICE,
    "pytorch_version" : torch.__version__,
    "numpy_version"   : np.__version__,
    "pandas_version"  : pd.__version__,
    "cuda_available"  : torch.cuda.is_available(),
    "gpu_name"        : torch.cuda.get_device_name(0) if torch.cuda.is_available() else "N/A",
    "dataset_root"    : DATASET_ROOT,
    "output_root"     : OUTPUT_ROOT,
}

log_path = os.path.join(OUTPUT_ROOT, "setup_log.json")
with open(log_path, "w") as f:
    json.dump(setup_log, f, indent=4)

print(f"\n✅ Setup log saved to: {log_path}")
print("\n── Setup Summary ─────────────────────────────────────────────────────")
for k, v in setup_log.items():
    print(f"   {k:<22}: {v}")

# %% Notebook cell 5
# ── Fix Cell: Correct Dataset Paths ───────────────────────────────────────────
# Overriding the paths defined in Cell 1.2 with the correct Kaggle input path

# ── Corrected Paths ───────────────────────────────────────────────────────────
DATASET_ROOT = os.getenv("DATASET_ROOT", "/kaggle/input/datasets/inboxhasibur/banglacaption20k")
CSV_PATH     = os.path.join(DATASET_ROOT, "captions.csv")
IMAGE_ROOT   = DATASET_ROOT

# Source-specific image folder paths
DIR_BNATURE  = os.path.join(DATASET_ROOT, "BNature")
DIR_BIBORON  = os.path.join(DATASET_ROOT, "Biboron")
DIR_BORNON   = os.path.join(DATASET_ROOT, "Bornon")

# ── Verify All Paths Exist ────────────────────────────────────────────────────
paths_to_check = {
    "captions.csv" : CSV_PATH,
    "BNature folder": DIR_BNATURE,
    "Biboron folder": DIR_BIBORON,
    "Bornon folder" : DIR_BORNON,
}

print("🔍 Verifying paths ...\n")
all_ok = True
for name, path in paths_to_check.items():
    exists = os.path.exists(path)
    status = "✅" if exists else "❌"
    print(f"   {status}  {name:<20} : {path}")
    if not exists:
        all_ok = False

# ── Update setup log with correct paths ───────────────────────────────────────
if all_ok:
    print("\n✅ All paths verified. Updating setup log ...")
    import json
    log_path = os.path.join(OUTPUT_ROOT, "setup_log.json")
    with open(log_path, "r") as f:
        setup_log = json.load(f)

    setup_log["dataset_root"] = DATASET_ROOT
    setup_log["csv_path"]     = CSV_PATH
    setup_log["dir_bnature"]  = DIR_BNATURE
    setup_log["dir_biboron"]  = DIR_BIBORON
    setup_log["dir_bornon"]   = DIR_BORNON

    with open(log_path, "w") as f:
        json.dump(setup_log, f, indent=4)

    print(f"✅ Setup log updated at: {log_path}")
else:
    print("\n❌ Some paths are missing. Please double-check the dataset input.")

