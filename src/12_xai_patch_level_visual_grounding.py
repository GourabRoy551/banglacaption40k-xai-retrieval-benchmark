"""
Notebook section 12: XAI: Patch-Level Visual Grounding

Generated from banglacaption40k-xai-retrieval-benchmark.ipynb. Run from the repository root.
Notebook-only shell and magic commands are preserved as comments.
"""

# %% Notebook cell 48
# ── Cell 12.1: Patch-Level Visual Grounding Heatmaps (Full Fixed) ─────────────

import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image as PILImage
import os
from tqdm import tqdm

# ── 1. Remove Old Hook if Exists & Re-register ────────────────────────────────
try:
    hook_handle.remove()
    print("   Removed previous hook.")
except:
    pass

patch_features_store = {}

def hook_fn(module, input, output):
    patch_features_store["feats"] = output

hook_handle = model.visual.transformer.resblocks[-1].register_forward_hook(hook_fn)
print("✅ Hook registered on last ViT transformer block.")

# ── 2. Inspect Hook Output Shape First ────────────────────────────────────────
print("\n🔍 Inspecting hook output shape ...")
_sample_img = preprocess_val(
    PILImage.open(df_test.iloc[0]["full_path"]).convert("RGB")
).unsqueeze(0).to(DEVICE)

with torch.no_grad():
    _ = model.visual(_sample_img)

raw_shape = patch_features_store["feats"].shape
print(f"   Hook raw output shape: {raw_shape}")
print(f"   Dimensions           : {patch_features_store['feats'].dim()}")

# ── 3. Define Shape-Safe Heatmap Function ─────────────────────────────────────
def generate_patch_heatmap(image_path, caption, model, tokenizer,
                            preprocess, device, patch_grid=7):
    """
    Generate a patch-level similarity heatmap for an image-caption pair.
    Handles all possible hook output shapes from OpenCLIP ViT.
    Returns: (original_image, heatmap_array, patch_sims_array)
    """
    model.eval()

    # Load image
    orig_img    = PILImage.open(image_path).convert("RGB")
    img_tensor  = preprocess(orig_img).unsqueeze(0).to(device)
    text_tokens = tokenizer([caption]).to(device)

    with torch.no_grad():
        # Trigger hook
        _ = model.visual(img_tensor)
        raw = patch_features_store["feats"]

        # ── Handle shape based on actual hook output ───────────────────────
        if raw.dim() == 3:
            # Could be (seq_len, batch, dim) or (batch, seq_len, dim)
            if raw.shape[1] == 1:
                # (seq_len, batch=1, dim) → take index 0 on dim 1
                patch_feats = raw[:, 0, :]          # (seq_len, dim)
            else:
                # (batch=1, seq_len, dim) → take index 0 on dim 0
                patch_feats = raw[0]                 # (seq_len, dim)
        elif raw.dim() == 2:
            patch_feats = raw                        # (seq_len, dim)
        else:
            patch_feats = raw.squeeze()

        # Cast to float32
        patch_feats = patch_feats.float()            # (seq_len, dim)
        visual_proj = model.visual.proj.float()      # (dim, 512)

        # Project to shared space
        patch_feats_proj = patch_feats @ visual_proj  # (seq_len, 512)

        # L2 normalize
        patch_feats_norm = F.normalize(patch_feats_proj, dim=-1)

        # Text embedding
        text_feat = model.encode_text(text_tokens).float()  # (1, 512)
        text_feat = F.normalize(text_feat, dim=-1)          # (1, 512)

        # Patch-text cosine similarity → (seq_len, 1) → flatten
        sims      = (patch_feats_norm @ text_feat.T)        # (seq_len, 1)
        sims      = sims.squeeze(-1)                        # (seq_len,)

        # Skip CLS token at index 0
        patch_sims = sims[1:].cpu().numpy()                 # (49,)

    # Reshape to 7×7
    heatmap = patch_sims.reshape(patch_grid, patch_grid)

    # Normalize to [0, 1]
    heatmap = (heatmap - heatmap.min()) / (
        heatmap.max() - heatmap.min() + 1e-8
    )

    return orig_img, heatmap, patch_sims

# ── 4. Test on One Sample ─────────────────────────────────────────────────────
print("\n🔍 Testing heatmap generation ...")
sample_row    = df_test.iloc[0]
test_img_path = sample_row["full_path"]
test_caption  = sample_row["caption_normalized"]

orig_img, heatmap, patch_sims = generate_patch_heatmap(
    test_img_path, test_caption,
    model, tokenizer, preprocess_val, DEVICE
)

print(f"   Image          : {sample_row['image_path']}")
print(f"   Caption        : {test_caption[:60]}")
print(f"   Heatmap shape  : {heatmap.shape}")
print(f"   patch_sims len : {len(patch_sims)}")
print(f"   Sim range      : min={patch_sims.min():.4f}  "
      f"max={patch_sims.max():.4f}")
print(f"✅ Heatmap generation working correctly.")

# %% Notebook cell 49
# ── Cell 12.2: Generate & Save Heatmap Figures ────────────────────────────────
# Generate patch-level heatmaps for representative examples from each source.
# Shows correct retrievals, incorrect retrievals, and cross-source examples.

import matplotlib.gridspec as gridspec
from scipy.ndimage import zoom

def overlay_heatmap_on_image(orig_img, heatmap, alpha=0.5, colormap="jet"):
    """
    Overlay a 7x7 heatmap on the original image.
    Upsamples heatmap to image size using bilinear interpolation.
    """
    img_w, img_h = orig_img.size
    scale_h = img_h / heatmap.shape[0]
    scale_w = img_w / heatmap.shape[1]
    heatmap_up = zoom(heatmap, (scale_h, scale_w), order=1)
    heatmap_up = np.clip(heatmap_up, 0, 1)

    cmap       = plt.get_cmap(colormap)
    heatmap_rgb= (cmap(heatmap_up)[:, :, :3] * 255).astype(np.uint8)
    heatmap_pil= PILImage.fromarray(heatmap_rgb).resize(
        (img_w, img_h), PILImage.BILINEAR
    )

    img_arr     = np.array(orig_img).astype(float)
    heat_arr    = np.array(heatmap_pil).astype(float)
    blended     = (1 - alpha) * img_arr + alpha * heat_arr
    blended     = np.clip(blended, 0, 255).astype(np.uint8)
    return PILImage.fromarray(blended), heatmap_up

# ── 1. Select Representative Samples (3 per source = 9 total) ─────────────────
print("🎨 Selecting samples for heatmap visualization ...")

np.random.seed(SEED)
heatmap_samples = []

for src in ["biboron", "bnature", "bornon"]:
    src_test = df_test[df_test["source"] == src]
    # Pick 3 random images from this source
    sampled = src_test.drop_duplicates("image_path").sample(
        n=3, random_state=SEED
    )
    for _, row in sampled.iterrows():
        # Get first caption for this image
        cap = df_test[df_test["image_path"] == row["image_path"]
                     ]["caption_normalized"].values[0]
        heatmap_samples.append({
            "image_path" : row["image_path"],
            "full_path"  : row["full_path"],
            "caption"    : cap,
            "source"     : src,
        })

print(f"   Total samples : {len(heatmap_samples)}")

# ── 2. Generate Heatmaps for All Samples ──────────────────────────────────────
print("\n🔥 Generating heatmaps ...")

results = []
for sample in tqdm(heatmap_samples, desc="Generating heatmaps"):
    orig_img, heatmap, patch_sims = generate_patch_heatmap(
        sample["full_path"], sample["caption"],
        model, tokenizer, preprocess_val, DEVICE
    )
    blended_img, heatmap_up = overlay_heatmap_on_image(
        orig_img, heatmap, alpha=0.45, colormap="jet"
    )
    results.append({
        **sample,
        "orig_img"   : orig_img,
        "heatmap"    : heatmap,
        "blended"    : blended_img,
        "patch_sims" : patch_sims,
    })

# ── 3. Plot 3×3 Grid: Original | Heatmap | Overlay ───────────────────────────
# One row per source, 3 samples per row, each showing overlay
fig, axes = plt.subplots(3, 3, figsize=(15, 12))
fig.suptitle("Patch-Level Visual Grounding Heatmaps — Bengali Captions",
             fontsize=14, fontweight="bold", y=1.01)

src_row = {"biboron": 0, "bnature": 1, "bornon": 2}
src_col_counter = {"biboron": 0, "bnature": 0, "bornon": 0}

for res in results:
    src = res["source"]
    row = src_row[src]
    col = src_col_counter[src]
    if col >= 3:
        continue

    ax = axes[row, col]
    ax.imshow(res["blended"])
    ax.axis("off")

    # Short caption for title
    short_cap = res["caption"][:45] + "..." \
        if len(res["caption"]) > 45 else res["caption"]
    ax.set_title(
        f"[{src.upper()}]\n{short_cap}",
        fontsize=7,
        color=SOURCE_COLORS[src],
        fontweight="bold",
        fontproperties=font_prop,
        pad=4
    )

    # Colored border
    for spine in ax.spines.values():
        spine.set_edgecolor(SOURCE_COLORS[src])
        spine.set_linewidth(2.5)
        spine.set_visible(True)

    src_col_counter[src] += 1

# Row labels
for src, row_idx in src_row.items():
    axes[row_idx, 0].set_ylabel(
        src.capitalize(), fontsize=12,
        fontweight="bold", color=SOURCE_COLORS[src],
        rotation=90, labelpad=10
    )

plt.tight_layout()
fig_path = os.path.join(DIR_XAI, "fig14_heatmaps_all_sources.png")
plt.savefig(fig_path, dpi=150, bbox_inches="tight")
plt.savefig(os.path.join(DIR_PAPER, "fig14_heatmaps_all_sources.pdf"),
            bbox_inches="tight")
plt.show()
print(f"✅ Figure saved → {fig_path}")

# ── 4. Plot Detailed View: Original + Heatmap Grid + Overlay for 3 samples ────
fig2, axes2 = plt.subplots(3, 3, figsize=(14, 13))
fig2.suptitle("Patch Heatmap Detail: Original | Patch Grid | Overlay",
              fontsize=13, fontweight="bold", y=1.01)

detail_samples = [results[0], results[3], results[6]]  # one per source

for row_idx, res in enumerate(detail_samples):
    src = res["source"]

    # Col 0: Original image
    axes2[row_idx, 0].imshow(res["orig_img"])
    axes2[row_idx, 0].set_title("Original Image", fontsize=9)
    axes2[row_idx, 0].axis("off")
    axes2[row_idx, 0].set_ylabel(
        src.capitalize(), fontsize=10,
        fontweight="bold", color=SOURCE_COLORS[src]
    )

    # Col 1: Raw 7x7 heatmap grid
    im = axes2[row_idx, 1].imshow(
        res["heatmap"], cmap="jet",
        vmin=0, vmax=1, interpolation="nearest"
    )
    axes2[row_idx, 1].set_title("Patch Similarity Grid (7×7)", fontsize=9)
    axes2[row_idx, 1].set_xticks(range(7))
    axes2[row_idx, 1].set_yticks(range(7))
    axes2[row_idx, 1].tick_params(labelsize=7)
    plt.colorbar(im, ax=axes2[row_idx, 1], fraction=0.046, pad=0.04)

    # Add similarity values in each cell
    for r in range(7):
        for c in range(7):
            val = res["heatmap"][r, c]
            axes2[row_idx, 1].text(
                c, r, f"{val:.2f}",
                ha="center", va="center",
                fontsize=6,
                color="white" if val > 0.5 else "black"
            )

    # Col 2: Blended overlay
    axes2[row_idx, 2].imshow(res["blended"])
    axes2[row_idx, 2].set_title("Heatmap Overlay", fontsize=9)
    axes2[row_idx, 2].axis("off")

    # Caption below
    short_cap = res["caption"][:55] + "..." \
        if len(res["caption"]) > 55 else res["caption"]
    fig2.text(
        0.5,
        1 - (row_idx + 1) / 3 + 0.01,
        short_cap,
        ha="center", fontsize=8.5,
        color=SOURCE_COLORS[src],
        fontproperties=font_prop
    )

plt.tight_layout()
fig2_path = os.path.join(DIR_XAI, "fig15_heatmap_detail.png")
plt.savefig(fig2_path, dpi=150, bbox_inches="tight")
plt.savefig(os.path.join(DIR_PAPER, "fig15_heatmap_detail.pdf"),
            bbox_inches="tight")
plt.show()
print(f"✅ Figure saved → {fig2_path}")

