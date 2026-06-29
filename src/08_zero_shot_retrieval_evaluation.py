"""
Notebook section 8: Zero-Shot Retrieval Evaluation

Generated from banglacaption40k-xai-retrieval-benchmark.ipynb. Run from the repository root.
Notebook-only shell and magic commands are preserved as comments.
"""

# %% Notebook cell 29
# ── Cell 8.1: Build Retrieval Index for Test Set ──────────────────────────────
# For retrieval evaluation we work on the TEST set only.
# We build:
#   - A pool of unique test images with their embeddings
#   - A pool of test captions with their embeddings
#   - Ground truth mappings: image_path → caption indices & vice versa

# ── 1. Get Test Set Unique Images ─────────────────────────────────────────────
print("🔨 Building retrieval index for test set ...\n")

test_unique_imgs = df_test.drop_duplicates("image_path")[
    ["image_path", "source", "full_path"]
].reset_index(drop=True)

print(f"   Test unique images   : {len(test_unique_imgs):,}")
print(f"   Test caption rows    : {len(df_test):,}")

# ── 2. Get Image Embeddings for Test Images ───────────────────────────────────
test_img_indices = [img_path_to_idx[p] for p in test_unique_imgs["image_path"]]
test_img_embs    = image_embeddings[test_img_indices]   # (6581, 512)

# Local index within test set: image_path → local index
test_img_local_idx = {
    path: i for i, path in enumerate(test_unique_imgs["image_path"].tolist())
}

print(f"   Test image embeddings shape  : {test_img_embs.shape}")

# ── 3. Get Text Embeddings for Test Captions ──────────────────────────────────
# Map each test row to its text embedding via uid
test_txt_indices = [uid_to_text_idx[uid] for uid in df_test["uid"].tolist()]
test_txt_embs    = text_embeddings[test_txt_indices]    # (32610, 512)

print(f"   Test text embeddings shape   : {test_txt_embs.shape}")

# ── 4. Build Ground Truth: image → caption indices ────────────────────────────
# For each image in test, which caption rows (local indices) belong to it?
img_to_cap_indices = {}   # image local idx → list of caption local indices
cap_to_img_index   = {}   # caption local idx → image local idx

for cap_local_idx, row in enumerate(
    tqdm(df_test.itertuples(), total=len(df_test), desc="Building GT mappings")
):
    img_local_idx = test_img_local_idx[row.image_path]

    if img_local_idx not in img_to_cap_indices:
        img_to_cap_indices[img_local_idx] = []
    img_to_cap_indices[img_local_idx].append(cap_local_idx)
    cap_to_img_index[cap_local_idx] = img_local_idx

print(f"\n── Ground Truth Summary ──────────────────────────────────────────────")
print(f"   Images with GT captions : {len(img_to_cap_indices):,}")
print(f"   Captions with GT image  : {len(cap_to_img_index):,}")

# Verify every test image has at least one caption
imgs_no_caps = [i for i in range(len(test_unique_imgs))
                if i not in img_to_cap_indices]
print(f"   Images with 0 captions  : {len(imgs_no_caps)} (must be 0)")

# ── 5. Sample GT Check ────────────────────────────────────────────────────────
print(f"\n── Sample GT Check ───────────────────────────────────────────────────")
for img_idx in list(img_to_cap_indices.keys())[:3]:
    img_path  = test_unique_imgs.iloc[img_idx]["image_path"]
    cap_idxs  = img_to_cap_indices[img_idx]
    cap_texts = df_test.iloc[cap_idxs]["caption_normalized"].tolist()
    print(f"\n   Image : {img_path}")
    print(f"   GT captions ({len(cap_texts)}):")
    for c in cap_texts[:2]:
        print(f"      → {c[:70]}")

# ── 6. Convert to Torch Tensors for Fast Matrix Operations ────────────────────
test_img_embs_t  = torch.tensor(test_img_embs,  dtype=torch.float32)
test_txt_embs_t  = torch.tensor(test_txt_embs,  dtype=torch.float32)

print(f"\n✅ Retrieval index built.")
print(f"   test_img_embs_t : {test_img_embs_t.shape}")
print(f"   test_txt_embs_t : {test_txt_embs_t.shape}")

# %% Notebook cell 30
# ── Cell 8.2: Retrieval Metrics Function ──────────────────────────────────────
# Define the core retrieval evaluation function.
# Computes Recall@1, Recall@5, Recall@10 and Median/Mean Rank
# for both image-to-text and text-to-image retrieval directions.

def compute_retrieval_metrics(
    query_embs,        # (N_queries, dim) — embeddings of queries
    gallery_embs,      # (N_gallery, dim) — embeddings of gallery items
    query_to_gt,       # dict: query_idx → list of correct gallery indices
    direction,         # str: "image-to-text" or "text-to-image"
    batch_size=256,    # process queries in batches to save memory
    device="cpu"
):
    """
    Compute retrieval metrics using cosine similarity (dot product of L2-normed embs).

    Returns dict with R@1, R@5, R@10, MedianRank, MeanRank.
    """
    N_queries  = query_embs.shape[0]
    N_gallery  = gallery_embs.shape[0]

    recalls    = {1: 0, 5: 0, 10: 0}
    ranks      = []

    query_embs_dev   = query_embs.to(device)
    gallery_embs_dev = gallery_embs.to(device)

    for i in tqdm(
        range(0, N_queries, batch_size),
        desc=f"Retrieval [{direction}]"
    ):
        batch_q      = query_embs_dev[i:i + batch_size]   # (B, dim)
        # Cosine similarity matrix: (B, N_gallery)
        sim_matrix   = torch.mm(batch_q, gallery_embs_dev.T)

        # Sort descending
        sorted_indices = torch.argsort(sim_matrix, dim=1, descending=True)
        sorted_indices = sorted_indices.cpu().numpy()

        for j, global_q_idx in enumerate(range(i, min(i + batch_size, N_queries))):
            gt_indices = query_to_gt.get(global_q_idx, [])
            if len(gt_indices) == 0:
                continue

            ranked = sorted_indices[j]   # gallery indices sorted by similarity

            # Find rank of best GT match (1-indexed)
            best_rank = N_gallery + 1
            for gt_idx in gt_indices:
                pos = np.where(ranked == gt_idx)[0]
                if len(pos) > 0:
                    best_rank = min(best_rank, int(pos[0]) + 1)  # 1-indexed

            ranks.append(best_rank)
            for k in [1, 5, 10]:
                if best_rank <= k:
                    recalls[k] += 1

    ranks    = np.array(ranks)
    n_valid  = len(ranks)

    metrics = {
        "R@1"        : round(recalls[1]  / n_valid * 100, 2),
        "R@5"        : round(recalls[5]  / n_valid * 100, 2),
        "R@10"       : round(recalls[10] / n_valid * 100, 2),
        "MedianRank" : int(np.median(ranks)),
        "MeanRank"   : round(float(np.mean(ranks)), 1),
        "N_queries"  : n_valid,
        "N_gallery"  : N_gallery,
    }
    return metrics

print("✅ Retrieval metrics function defined.")
print("\n── Function Summary ──────────────────────────────────────────────────")
print("   Metrics computed : R@1, R@5, R@10, Median Rank, Mean Rank")
print("   Similarity       : Cosine (dot product of L2-normalized embeddings)")
print("   GT matching      : Best rank among all ground truth matches")
print("   Batch processing : Yes (memory efficient)")

# %% Notebook cell 31
# ── Cell 8.3: Run Zero-Shot Retrieval Evaluation ──────────────────────────────
# Evaluate the pretrained xlm-roberta-base-ViT-B-32 model on the test set
# WITHOUT any fine-tuning. This is the zero-shot baseline.
#
# Two directions:
#   1. Image-to-Text (I→T): given an image, rank all test captions
#   2. Text-to-Image (T→I): given a caption, rank all test images

EVAL_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ── 1. Build GT Mappings for Both Directions ──────────────────────────────────

# Direction 1: Image → Text
# query = image local idx, gallery = caption local idx
i2t_query_to_gt = img_to_cap_indices   # already built in Cell 8.1

# Direction 2: Text → Image
# query = caption local idx, gallery = image local idx
t2i_query_to_gt = {}
for cap_idx, img_idx in cap_to_img_index.items():
    t2i_query_to_gt[cap_idx] = [img_idx]

print("── Zero-Shot Retrieval Evaluation ────────────────────────────────────")
print(f"   Model          : xlm-roberta-base-ViT-B-32 (zero-shot)")
print(f"   Test images    : {test_img_embs_t.shape[0]:,}")
print(f"   Test captions  : {test_txt_embs_t.shape[0]:,}")
print(f"   Device         : {EVAL_DEVICE}\n")

# ── 2. Image-to-Text Retrieval ─────────────────────────────────────────────────
# Query: each test image | Gallery: all test captions
print("▶ Running Image → Text retrieval ...")
i2t_metrics = compute_retrieval_metrics(
    query_embs   = test_img_embs_t,
    gallery_embs = test_txt_embs_t,
    query_to_gt  = i2t_query_to_gt,
    direction    = "image-to-text",
    batch_size   = 256,
    device       = EVAL_DEVICE
)

print(f"\n   Image→Text Results:")
print(f"   R@1={i2t_metrics['R@1']}%  R@5={i2t_metrics['R@5']}%  "
      f"R@10={i2t_metrics['R@10']}%  "
      f"MedianRank={i2t_metrics['MedianRank']}  "
      f"MeanRank={i2t_metrics['MeanRank']}")

# ── 3. Text-to-Image Retrieval ─────────────────────────────────────────────────
# Query: each test caption | Gallery: all test images
print("\n▶ Running Text → Image retrieval ...")
t2i_metrics = compute_retrieval_metrics(
    query_embs   = test_txt_embs_t,
    gallery_embs = test_img_embs_t,
    query_to_gt  = t2i_query_to_gt,
    direction    = "text-to-image",
    batch_size   = 512,
    device       = EVAL_DEVICE
)

print(f"\n   Text→Image Results:")
print(f"   R@1={t2i_metrics['R@1']}%  R@5={t2i_metrics['R@5']}%  "
      f"R@10={t2i_metrics['R@10']}%  "
      f"MedianRank={t2i_metrics['MedianRank']}  "
      f"MeanRank={t2i_metrics['MeanRank']}")

# ── 4. Build Results Table ─────────────────────────────────────────────────────
zeroshot_results = pd.DataFrame([
    {
        "Model"      : "xlm-roberta-base-ViT-B-32",
        "Setting"    : "Zero-Shot",
        "Direction"  : "Image → Text",
        "R@1"        : i2t_metrics["R@1"],
        "R@5"        : i2t_metrics["R@5"],
        "R@10"       : i2t_metrics["R@10"],
        "MedianRank" : i2t_metrics["MedianRank"],
        "MeanRank"   : i2t_metrics["MeanRank"],
        "N_queries"  : i2t_metrics["N_queries"],
        "N_gallery"  : i2t_metrics["N_gallery"],
    },
    {
        "Model"      : "xlm-roberta-base-ViT-B-32",
        "Setting"    : "Zero-Shot",
        "Direction"  : "Text → Image",
        "R@1"        : t2i_metrics["R@1"],
        "R@5"        : t2i_metrics["R@5"],
        "R@10"       : t2i_metrics["R@10"],
        "MedianRank" : t2i_metrics["MedianRank"],
        "MeanRank"   : t2i_metrics["MeanRank"],
        "N_queries"  : t2i_metrics["N_queries"],
        "N_gallery"  : t2i_metrics["N_gallery"],
    },
])

# Save results
zs_results_path = os.path.join(DIR_TABLES, "14_zeroshot_retrieval_results.csv")
zeroshot_results.to_csv(zs_results_path, index=False)
print(f"\n✅ Zero-shot results saved → {zs_results_path}")

# ── 5. Print Clean Results Table ──────────────────────────────────────────────
print(f"\n── Zero-Shot Retrieval Results Table ─────────────────────────────────")
print(f"{'Direction':<16} {'R@1':>6} {'R@5':>6} {'R@10':>6} "
      f"{'MedRank':>9} {'MeanRank':>9}")
print("─" * 58)
for _, row in zeroshot_results.iterrows():
    print(f"{row['Direction']:<16} {row['R@1']:>6.2f} {row['R@5']:>6.2f} "
          f"{row['R@10']:>6.2f} {row['MedianRank']:>9} {row['MeanRank']:>9.1f}")

# ── 6. Save for Paper: All Results Tracker ────────────────────────────────────
# This grows as we add fine-tuned and source-wise results
all_results = zeroshot_results.copy()
all_results_path = os.path.join(DIR_TABLES, "00_all_results_tracker.csv")
all_results.to_csv(all_results_path, index=False)
print(f"\n✅ All-results tracker initialized → {all_results_path}")

# %% Notebook cell 32
# ── Fix Cell: Install Bengali Font for Matplotlib ─────────────────────────────
# Matplotlib cannot render Bengali by default.
# We install Noto Sans Bengali which fully supports Bengali Unicode.

import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import os

# ── 1. Install Noto Sans Bengali ──────────────────────────────────────────────
print("📦 Installing Noto Sans Bengali font ...")
os.system("apt-get install -y fonts-noto-cjk fonts-noto > /dev/null 2>&1")
os.system("pip install -q requests")

# Download Noto Sans Bengali directly
import urllib.request
font_url  = "https://github.com/googlefonts/noto-fonts/raw/main/hinted/ttf/NotoSansBengali/NotoSansBengali-Regular.ttf"
font_path = "/usr/share/fonts/NotoSansBengali-Regular.ttf"

if not os.path.exists(font_path):
    print("   Downloading NotoSansBengali-Regular.ttf ...")
    urllib.request.urlretrieve(font_url, font_path)
    print("   ✅ Font downloaded.")
else:
    print("   ✅ Font already exists.")

# ── 2. Register Font with Matplotlib ──────────────────────────────────────────
fm.fontManager.addfont(font_path)
font_prop = fm.FontProperties(fname=font_path)
BENGALI_FONT = font_prop.get_name()

# Clear matplotlib font cache
import shutil
cache_dir = fm.get_cachedir()
cache_file = os.path.join(cache_dir, "fontlist-v330.json")
for f in os.listdir(cache_dir):
    if f.startswith("fontlist"):
        os.remove(os.path.join(cache_dir, f))
        print(f"   Cleared font cache: {f}")

fm._load_fontmanager(try_read_cache=False)
fm.fontManager.addfont(font_path)

plt.rcParams["font.family"] = BENGALI_FONT
print(f"\n✅ Bengali font registered: {BENGALI_FONT}")

# ── 3. Quick Font Test ─────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 2))
ax.text(0.5, 0.6,
        "বাংলা ক্যাপশন পরীক্ষা — একটি ছেলে মাঠে ফুটবল খেলছে।",
        ha="center", va="center", fontsize=14,
        fontproperties=font_prop)
ax.text(0.5, 0.25,
        "BanglaCaption40K — Bengali Font Test ✅",
        ha="center", va="center", fontsize=11, color="gray",
        fontproperties=font_prop)
ax.axis("off")
plt.tight_layout()
font_test_path = os.path.join(DIR_FIGURES, "font_test.png")
plt.savefig(font_test_path, dpi=150, bbox_inches="tight")
plt.show()
print(f"✅ Font test saved → {font_test_path}")
print("\n   If Bengali text is readable above, proceed to re-render the figure.")

# %% Notebook cell 33
# ── Fix Cell (Corrected): Register Bengali Font ───────────────────────────────
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import os

font_path = "/usr/share/fonts/NotoSansBengali-Regular.ttf"

# ── 1. Clear Matplotlib Font Cache (new method) ───────────────────────────────
import matplotlib
cache_dir = matplotlib.get_cachedir()
print(f"📁 Font cache dir: {cache_dir}")

for f in os.listdir(cache_dir):
    if f.startswith("fontlist"):
        os.remove(os.path.join(cache_dir, f))
        print(f"   Cleared: {f}")

# ── 2. Register Font ──────────────────────────────────────────────────────────
fm._load_fontmanager(try_read_cache=False)
fm.fontManager.addfont(font_path)
font_prop  = fm.FontProperties(fname=font_path)
BENGALI_FONT = font_prop.get_name()
plt.rcParams["font.family"] = BENGALI_FONT
print(f"\n✅ Bengali font registered: {BENGALI_FONT}")

# ── 3. Font Test ──────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(9, 2))
ax.text(0.5, 0.65,
        "বাংলা ক্যাপশন পরীক্ষা — একটি ছেলে মাঠে ফুটবল খেলছে।",
        ha="center", va="center", fontsize=14,
        fontproperties=font_prop)
ax.text(0.5, 0.25,
        "BanglaCaption40K — Bengali Font Test",
        ha="center", va="center", fontsize=11,
        color="gray", fontproperties=font_prop)
ax.axis("off")
plt.tight_layout()
font_test_path = os.path.join(DIR_FIGURES, "font_test.png")
plt.savefig(font_test_path, dpi=150, bbox_inches="tight")
plt.show()
print(f"✅ Font test saved → {font_test_path}")

# %% Notebook cell 34
# ── Cell 8.4 (Final): Qualitative I→T Examples ────────────────────────────────
# Fix 1: Use font_prop ONLY for Bengali text, not globally
# Fix 2: Remove transform argument from axhline

import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

# Reset global font back to default (so axes labels stay in English)
plt.rcParams.update(plt.rcParamsDefault)
plt.rcParams.update({
    "font.family"   : "DejaVu Sans",
    "font.size"     : 11,
    "figure.dpi"    : 150,
})

N_QUAL             = 3
sample_img_indices = [0, 100, 500]

fig, axes = plt.subplots(N_QUAL, 1, figsize=(15, N_QUAL * 5.5))
fig.suptitle("Zero-Shot Image-to-Text Retrieval — Qualitative Examples",
             fontsize=13, fontweight="bold")

for plot_idx, img_local_idx in enumerate(
    tqdm(sample_img_indices, desc="Rendering qualitative examples")
):
    ax = axes[plot_idx]
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    img_path  = test_unique_imgs.iloc[img_local_idx]["image_path"]
    full_path = test_unique_imgs.iloc[img_local_idx]["full_path"]
    source    = test_unique_imgs.iloc[img_local_idx]["source"]
    gt_caps   = set(img_to_cap_indices[img_local_idx])

    # Compute top-5 retrieved captions
    img_emb   = test_img_embs_t[img_local_idx].unsqueeze(0).to(EVAL_DEVICE)
    sims      = torch.mm(img_emb, test_txt_embs_t.to(EVAL_DEVICE).T).squeeze()
    top5_idxs = torch.argsort(sims, descending=True)[:5].cpu().numpy()

    # ── Image panel (left side using inset_axes) ──────────────────────────────
    from mpl_toolkits.axes_grid1.inset_locator import inset_axes
    ax_img = inset_axes(ax, width="18%", height="90%",
                        loc="center left",
                        bbox_to_anchor=(0.0, 0.0, 1, 1),
                        bbox_transform=ax.transAxes,
                        borderpad=0)
    try:
        img = PILImage.open(full_path).convert("RGB")
        ax_img.imshow(img)
    except:
        ax_img.text(0.5, 0.5, "N/A", ha="center", va="center")

    # Source label — English only, default font
    ax_img.set_title(
        f"[{source.upper()}]\n{os.path.basename(img_path)}",
        fontsize=7.5, fontweight="bold",
        color=SOURCE_COLORS[source]
    )
    ax_img.axis("off")

    # ── Caption panel (right side) ────────────────────────────────────────────
    y_pos = 0.93

    # Query label — English, default font
    ax.text(0.22, y_pos,
            f"Query: {img_path}",
            transform=ax.transAxes,
            fontsize=9, fontweight="bold", color="#222222", va="top")
    y_pos -= 0.13

    for rank, cap_idx in enumerate(top5_idxs, start=1):
        cap_text  = df_test.iloc[cap_idx]["caption_normalized"]
        is_gt     = cap_idx in gt_caps
        sim_score = float(sims[cap_idx].cpu())
        gt_marker = "GT [correct]" if is_gt else "[wrong]"
        color     = "#1B5E20" if is_gt else "#B71C1C"
        short_cap = cap_text[:88] + "..." if len(cap_text) > 88 else cap_text

        # Rank + sim score — English, default font
        ax.text(0.22, y_pos,
                f"Rank {rank}  {gt_marker}   sim={sim_score:.3f}",
                transform=ax.transAxes,
                fontsize=8.5, color=color, fontweight="bold", va="top")
        y_pos -= 0.09

        # Bengali caption — Noto Sans Bengali font_prop
        ax.text(0.23, y_pos,
                short_cap,
                transform=ax.transAxes,
                fontsize=9, color=color, va="top",
                fontproperties=font_prop)
        y_pos -= 0.11

    # Divider — no transform argument
    ax.plot([0.21, 0.99], [0.03, 0.03],
            color="#DDDDDD", linewidth=0.8,
            transform=ax.transAxes)

plt.tight_layout()
fig_path = os.path.join(DIR_FIGURES, "fig09_zeroshot_qualitative_i2t.png")
plt.savefig(fig_path, dpi=150, bbox_inches="tight")
plt.savefig(os.path.join(DIR_PAPER, "fig09_zeroshot_qualitative_i2t.pdf"),
            bbox_inches="tight")
plt.show()
print(f"✅ Figure saved → {fig_path}")

