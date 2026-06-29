"""
Notebook section 6: Model Loading (Multilingual CLIP-style)

Generated from banglacaption40k-xai-retrieval-benchmark.ipynb. Run from the repository root.
Notebook-only shell and magic commands are preserved as comments.
"""

# %% Notebook cell 23
# ── Cell 6.1: Load Multilingual CLIP Model ────────────────────────────────────
# We use M-CLIP (Multilingual CLIP) which connects a multilingual text encoder
# (XLM-RoBERTa based) with CLIP's image encoder.
# This is the most suitable model for Bengali image-text alignment because:
#   - CLIP's image encoder is strong for visual features
#   - XLM-RoBERTa covers Bengali in its multilingual training
#   - No Bengali-specific pretraining needed for zero-shot baseline

from transformers import CLIPProcessor, CLIPModel
import open_clip
import torch

# ── 1. Check Available GPU Memory Before Loading ──────────────────────────────
if torch.cuda.is_available():
    torch.cuda.empty_cache()
    free_mem = torch.cuda.mem_get_info()[0] / 1e9
    total_mem = torch.cuda.mem_get_info()[1] / 1e9
    print(f"🖥️  GPU Memory — Free: {free_mem:.2f} GB / Total: {total_mem:.2f} GB")

# ── 2. Define Model Options (we try best available for Bengali) ────────────────
# Strategy: Use OpenCLIP with a multilingual-friendly backbone
# Model: xlm-roberta-base-ViT-B-32 from open_clip
#        - ViT-B/32 image encoder (same as original CLIP)
#        - XLM-RoBERTa text encoder (multilingual, covers Bengali)
# Pretrained weights: laion5b_s13b_b90k (best available multilingual)

MODEL_NAME     = "xlm-roberta-base-ViT-B-32"
PRETRAINED     = "laion5b_s13b_b90k"

print(f"\n📦 Loading model: {MODEL_NAME}")
print(f"   Pretrained  : {PRETRAINED}")
print(f"   Loading to  : {DEVICE}\n")

# ── 3. Load Model and Transforms ──────────────────────────────────────────────
model, preprocess_train, preprocess_val = open_clip.create_model_and_transforms(
    MODEL_NAME,
    pretrained=PRETRAINED,
    device=DEVICE
)
model.eval()

# ── 4. Load Tokenizer ─────────────────────────────────────────────────────────
tokenizer = open_clip.get_tokenizer(MODEL_NAME)
print("✅ Model loaded successfully.")

# ── 5. Model Architecture Summary ─────────────────────────────────────────────
total_params     = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

print(f"\n── Model Summary ─────────────────────────────────────────────────────")
print(f"   Model name         : {MODEL_NAME}")
print(f"   Pretrained on      : {PRETRAINED}")
print(f"   Total parameters   : {total_params/1e6:.1f}M")
print(f"   Trainable params   : {trainable_params/1e6:.1f}M")
print(f"   Device             : {next(model.parameters()).device}")

# ── 6. Check Image and Text Embedding Dimensions ──────────────────────────────
print(f"\n── Embedding Dimensions ──────────────────────────────────────────────")
with torch.no_grad():
    # Dummy image
    dummy_img = torch.zeros(1, 3, 224, 224).to(DEVICE)
    img_feat  = model.encode_image(dummy_img)
    print(f"   Image embedding dim : {img_feat.shape[-1]}")

    # Dummy text (Bengali test)
    dummy_text  = tokenizer(["একটি ছেলে মাঠে ফুটবল খেলছে।"]).to(DEVICE)
    text_feat   = model.encode_text(dummy_text)
    print(f"   Text embedding dim  : {text_feat.shape[-1]}")

print(f"\n✅ Bengali tokenization test passed.")
print(f"   Test caption : 'একটি ছেলে মাঠে ফুটবল খেলছে।'")
print(f"   Text feature shape: {text_feat.shape}")

# ── 7. Check GPU Memory After Loading ─────────────────────────────────────────
if torch.cuda.is_available():
    used_mem = (total_mem - torch.cuda.mem_get_info()[0] / 1e9)
    print(f"\n🖥️  GPU Memory used by model: ~{used_mem:.2f} GB")

# ── 8. Save Model Config to Log ───────────────────────────────────────────────
model_config = {
    "model_name"       : MODEL_NAME,
    "pretrained"       : PRETRAINED,
    "total_params_M"   : round(total_params / 1e6, 1),
    "image_embed_dim"  : int(img_feat.shape[-1]),
    "text_embed_dim"   : int(text_feat.shape[-1]),
    "device"           : str(next(model.parameters()).device),
}

config_path = os.path.join(DIR_MODELS, "model_config.json")
with open(config_path, "w") as f:
    json.dump(model_config, f, indent=4)
print(f"\n✅ Model config saved → {config_path}")

# %% Notebook cell 24
# ── Cell 6.2: Verify Bengali Tokenization Quality ─────────────────────────────
# Before computing embeddings for 217K captions, we verify the tokenizer
# handles Bengali text correctly and check token length distribution.
# This is important for the paper's methodology section.

# ── 1. Test Tokenization on Sample Bengali Captions ──────────────────────────
print("🔤 Testing Bengali tokenization quality ...\n")

test_captions = [
    "একটি ছেলে মাঠে ফুটবল খেলছে।",                          # Simple sentence
    "সবুজ শার্ট পরা দুজন লোক উঠোনে দাঁড়িয়ে আছে।",           # Medium sentence
    "চারজন অন-ডিউটি ফায়ারম্যান একটি ফায়ার ট্রাকের সামনে কথা বলছে।",  # Longer
    "১ জন রিক্সাওয়ালা ১ জন পুরুষ এবং ১ জন মহিলা যাত্রী নিয়ে যাচ্ছে।",  # Numbers
    "বাটির মাঝে একটি কালো দাগ আছে ।",                        # Short Bornon-style
]

print(f"{'Caption':<60} {'Words':>6} {'Tokens':>7}")
print("─" * 76)
for cap in test_captions:
    tokens     = tokenizer([cap])
    # Count non-padding tokens
    token_ids  = tokens[0]
    n_tokens   = (token_ids != 1).sum().item()   # 1 = pad token for XLM-R
    n_words    = len(cap.split())
    short_cap  = cap[:57] + "..." if len(cap) > 57 else cap
    print(f"{short_cap:<60} {n_words:>6} {n_tokens:>7}")

# ── 2. Token Length Distribution Over Full Dataset ────────────────────────────
print("\n📊 Computing token lengths for full dataset (sample of 10,000) ...")

sample_captions = df_clean["caption_normalized"].sample(
    n=10000, random_state=SEED
).tolist()

token_lengths = []
BATCH = 512
for i in tqdm(range(0, len(sample_captions), BATCH), desc="Tokenizing sample"):
    batch     = sample_captions[i:i+BATCH]
    tokens    = tokenizer(batch)
    for tok in tokens:
        n_tok = (tok != 1).sum().item()
        token_lengths.append(n_tok)

token_lengths = np.array(token_lengths)

print(f"\n── Token Length Statistics (sample n=10,000) ─────────────────────────")
print(f"   Min tokens    : {token_lengths.min()}")
print(f"   Max tokens    : {token_lengths.max()}")
print(f"   Mean tokens   : {token_lengths.mean():.2f}")
print(f"   Median tokens : {np.median(token_lengths):.1f}")
print(f"   Std tokens    : {token_lengths.std():.2f}")
print(f"   > 77 tokens   : {(token_lengths > 77).sum()} captions "
      f"({(token_lengths > 77).mean()*100:.2f}%)")
# Note: CLIP/OpenCLIP default context length is 77 tokens

# ── 3. Plot Token Length Distribution ─────────────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 4))
ax.hist(token_lengths, bins=40, color="#5C6BC0",
        edgecolor="white", linewidth=0.4, alpha=0.9)
ax.axvline(token_lengths.mean(), color="red", linestyle="--",
           linewidth=1.5, label=f"Mean = {token_lengths.mean():.1f}")
ax.axvline(77, color="orange", linestyle="--",
           linewidth=1.5, label="CLIP max context = 77")
ax.set_title("Bengali Caption Token Length Distribution (XLM-RoBERTa Tokenizer)",
             fontsize=12, fontweight="bold")
ax.set_xlabel("Number of Tokens")
ax.set_ylabel("Number of Captions")
ax.legend(fontsize=10)
ax.grid(axis="y", linestyle="--", alpha=0.5)
ax.set_axisbelow(True)

plt.tight_layout()
fig_path = os.path.join(DIR_FIGURES, "fig07_token_length_distribution.png")
plt.savefig(fig_path, dpi=150, bbox_inches="tight")
plt.savefig(os.path.join(DIR_PAPER, "fig07_token_length_distribution.pdf"),
            bbox_inches="tight")
plt.show()
print(f"✅ Figure saved → {fig_path}")

# ── 4. Save Tokenization Stats ────────────────────────────────────────────────
tok_stats = {
    "Tokenizer"              : "XLM-RoBERTa (xlm-roberta-base-ViT-B-32)",
    "Sample size"            : 10000,
    "Min tokens"             : int(token_lengths.min()),
    "Max tokens"             : int(token_lengths.max()),
    "Mean tokens"            : round(float(token_lengths.mean()), 2),
    "Median tokens"          : float(np.median(token_lengths)),
    "Std tokens"             : round(float(token_lengths.std()), 2),
    "Captions > 77 tokens"   : int((token_lengths > 77).sum()),
    "Pct > 77 tokens"        : round(float((token_lengths > 77).mean() * 100), 2),
    "CLIP context length"    : 77,
}

tok_df   = pd.DataFrame(tok_stats.items(), columns=["Property", "Value"])
tok_path = os.path.join(DIR_TABLES, "13_tokenization_stats.csv")
tok_df.to_csv(tok_path, index=False)
print(f"✅ Tokenization stats saved → {tok_path}")

