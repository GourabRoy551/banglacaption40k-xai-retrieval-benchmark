"""
Notebook section 7: Embedding Computation & Caching

Generated from banglacaption40k-xai-retrieval-benchmark.ipynb. Run from the repository root.
Notebook-only shell and magic commands are preserved as comments.
"""

# %% Notebook cell 26
# ── Cell 7.1: Compute & Cache Image Embeddings ────────────────────────────────
# Compute image embeddings for all unique images in the dataset.
# We cache them to disk so we never recompute (saves ~10 min each run).
# Only unique image_paths are embedded (43,868 images, not 217K rows).

import torch
import numpy as np
from PIL import Image as PILImage
from tqdm import tqdm
import os

# ── 1. Get All Unique image_paths ─────────────────────────────────────────────
unique_img_df = df_clean.drop_duplicates("image_path")[
    ["image_path", "source", "full_path"]
].reset_index(drop=True)

print(f"📸 Total unique images to embed : {len(unique_img_df):,}")
print(f"   Batch size                   : 128")
print(f"   Device                       : {DEVICE}\n")

# ── 2. Define Image Embedding Function ────────────────────────────────────────
BATCH_SIZE_IMG = 128

def compute_image_embeddings(img_paths, model, preprocess, device, batch_size=128):
    """
    Compute L2-normalized image embeddings for a list of full image paths.
    Returns: np.ndarray of shape (N, embed_dim)
    """
    all_embeddings = []
    model.eval()

    for i in tqdm(range(0, len(img_paths), batch_size), desc="Embedding images"):
        batch_paths = img_paths[i:i + batch_size]
        images      = []

        for path in batch_paths:
            try:
                img = PILImage.open(path).convert("RGB")
                images.append(preprocess_val(img))
            except Exception as e:
                # If image fails to load, use a blank tensor
                images.append(torch.zeros(3, 224, 224))

        image_tensor = torch.stack(images).to(device)

        with torch.no_grad():
            feats = model.encode_image(image_tensor)
            # L2 normalize
            feats = feats / feats.norm(dim=-1, keepdim=True)

        all_embeddings.append(feats.cpu().numpy())

    return np.vstack(all_embeddings)

# ── 3. Check if Cache Already Exists ──────────────────────────────────────────
img_embed_path     = os.path.join(DIR_EMBEDDINGS, "image_embeddings.npy")
img_paths_cache    = os.path.join(DIR_EMBEDDINGS, "image_paths.npy")

if os.path.exists(img_embed_path) and os.path.exists(img_paths_cache):
    print("✅ Cache found! Loading image embeddings from disk ...")
    image_embeddings = np.load(img_embed_path)
    cached_paths     = np.load(img_paths_cache, allow_pickle=True)
    print(f"   Loaded shape : {image_embeddings.shape}")
else:
    print("🔄 Cache not found. Computing image embeddings ...\n")

    full_paths_list = unique_img_df["full_path"].tolist()
    image_embeddings = compute_image_embeddings(
        full_paths_list, model, preprocess_val, DEVICE, BATCH_SIZE_IMG
    )

    # Save to disk
    np.save(img_embed_path,  image_embeddings)
    np.save(img_paths_cache, np.array(unique_img_df["image_path"].tolist()))
    print(f"\n✅ Image embeddings saved → {img_embed_path}")
    print(f"   Shape : {image_embeddings.shape}")

# ── 4. Build image_path → embedding index lookup ──────────────────────────────
img_path_list  = unique_img_df["image_path"].tolist()
img_path_to_idx = {path: idx for idx, path in enumerate(img_path_list)}

# ── 5. Verify Embeddings ──────────────────────────────────────────────────────
print(f"\n── Embedding Verification ────────────────────────────────────────────")
print(f"   Total embeddings  : {image_embeddings.shape[0]:,}")
print(f"   Embedding dim     : {image_embeddings.shape[1]}")
print(f"   dtype             : {image_embeddings.dtype}")

# Check L2 norms (should all be ~1.0 after normalization)
norms = np.linalg.norm(image_embeddings[:100], axis=1)
print(f"   L2 norm (first 100) — Min: {norms.min():.4f}, "
      f"Max: {norms.max():.4f}, Mean: {norms.mean():.4f}")

# ── 6. GPU Memory After Embedding ─────────────────────────────────────────────
if torch.cuda.is_available():
    torch.cuda.empty_cache()
    free_mem = torch.cuda.mem_get_info()[0] / 1e9
    print(f"\n🖥️  GPU free memory after embedding: {free_mem:.2f} GB")

# ── 7. File Size on Disk ──────────────────────────────────────────────────────
file_size_mb = os.path.getsize(img_embed_path) / 1e6
print(f"💾 Embedding file size on disk : {file_size_mb:.1f} MB")

# %% Notebook cell 27
# ── Cell 7.2: Compute & Cache Text Embeddings ─────────────────────────────────
# Compute L2-normalized text embeddings for all 217,526 captions.
# We embed the normalized Bengali captions using the XLM-RoBERTa text encoder.
# Cached to disk to avoid recomputation across experiments.

# ── 1. Define Text Embedding Function ─────────────────────────────────────────
BATCH_SIZE_TXT = 512   # Larger batch for text (less memory than images)

def compute_text_embeddings(captions, model, tokenizer, device, batch_size=512):
    """
    Compute L2-normalized text embeddings for a list of Bengali captions.
    Returns: np.ndarray of shape (N, embed_dim)
    """
    all_embeddings = []
    model.eval()

    for i in tqdm(range(0, len(captions), batch_size), desc="Embedding captions"):
        batch = captions[i:i + batch_size]

        tokens = tokenizer(batch).to(device)

        with torch.no_grad():
            feats = model.encode_text(tokens)
            # L2 normalize
            feats = feats / feats.norm(dim=-1, keepdim=True)

        all_embeddings.append(feats.cpu().numpy())

    return np.vstack(all_embeddings)

# ── 2. Check Cache ─────────────────────────────────────────────────────────────
text_embed_path  = os.path.join(DIR_EMBEDDINGS, "text_embeddings.npy")
text_idx_path    = os.path.join(DIR_EMBEDDINGS, "text_uids.npy")

if os.path.exists(text_embed_path) and os.path.exists(text_idx_path):
    print("✅ Cache found! Loading text embeddings from disk ...")
    text_embeddings = np.load(text_embed_path)
    text_uids       = np.load(text_idx_path, allow_pickle=True)
    print(f"   Loaded shape : {text_embeddings.shape}")
else:
    print(f"🔄 Cache not found. Computing text embeddings ...")
    print(f"   Total captions : {len(df_clean):,}")
    print(f"   Batch size     : {BATCH_SIZE_TXT}\n")

    captions_list   = df_clean["caption_normalized"].tolist()
    text_embeddings = compute_text_embeddings(
        captions_list, model, tokenizer, DEVICE, BATCH_SIZE_TXT
    )
    text_uids = df_clean["uid"].values

    # Save to disk
    np.save(text_embed_path, text_embeddings)
    np.save(text_idx_path,   text_uids)
    print(f"\n✅ Text embeddings saved → {text_embed_path}")
    print(f"   Shape : {text_embeddings.shape}")

# ── 3. Build uid → text embedding index lookup ────────────────────────────────
uid_to_text_idx = {uid: idx for idx, uid in enumerate(df_clean["uid"].tolist())}

# ── 4. Verify Embeddings ──────────────────────────────────────────────────────
print(f"\n── Text Embedding Verification ───────────────────────────────────────")
print(f"   Total embeddings  : {text_embeddings.shape[0]:,}")
print(f"   Embedding dim     : {text_embeddings.shape[1]}")
print(f"   dtype             : {text_embeddings.dtype}")

norms = np.linalg.norm(text_embeddings[:100], axis=1)
print(f"   L2 norm (first 100) — Min: {norms.min():.4f}, "
      f"Max: {norms.max():.4f}, Mean: {norms.mean():.4f}")

# ── 5. Quick Sanity Check: Image-Text Similarity ──────────────────────────────
# Check cosine similarity between a matched image-caption pair vs random pair
print(f"\n── Sanity Check: Matched vs Random Similarity ────────────────────────")
# Pick first image and its first caption
sample_row      = df_clean.iloc[0]
sample_img_idx  = img_path_to_idx[sample_row["image_path"]]
sample_txt_idx  = 0  # First row = first caption

img_emb  = image_embeddings[sample_img_idx]   # shape (512,)
txt_emb  = text_embeddings[sample_txt_idx]     # shape (512,)

# Matched similarity
matched_sim = float(np.dot(img_emb, txt_emb))

# Random image similarity (use image at index 5000)
rand_img_emb = image_embeddings[5000]
random_sim   = float(np.dot(rand_img_emb, txt_emb))

print(f"   Caption     : {sample_row['caption_normalized'][:60]}")
print(f"   Image path  : {sample_row['image_path']}")
print(f"   Matched sim : {matched_sim:.4f}")
print(f"   Random sim  : {random_sim:.4f}")
print(f"   {'✅ Matched > Random — model distinguishes pairs!' if matched_sim > random_sim else '⚠️  Random >= Matched — check embeddings'}")

# ── 6. GPU and Disk Summary ───────────────────────────────────────────────────
if torch.cuda.is_available():
    torch.cuda.empty_cache()
    free_mem = torch.cuda.mem_get_info()[0] / 1e9
    print(f"\n🖥️  GPU free memory after text embedding: {free_mem:.2f} GB")

txt_file_size = os.path.getsize(text_embed_path) / 1e6
img_file_size = os.path.getsize(img_embed_path)  / 1e6
print(f"💾 Text embedding file size  : {txt_file_size:.1f} MB")
print(f"💾 Image embedding file size : {img_file_size:.1f} MB")
print(f"💾 Total embedding cache     : {txt_file_size + img_file_size:.1f} MB")

