"""
Notebook section 9: Fine-Tuning with Contrastive Loss

Generated from banglacaption40k-xai-retrieval-benchmark.ipynb. Run from the repository root.
Notebook-only shell and magic commands are preserved as comments.
"""

# %% Notebook cell 36
# ── Cell 9.1: Setup Fine-Tuning Components ────────────────────────────────────
# We fine-tune ONLY the projection layers (image_projection + text_projection)
# while keeping the ViT image encoder and XLM-RoBERTa text encoder FROZEN.
# This is memory-efficient and avoids catastrophic forgetting.
#
# Training objective: InfoNCE contrastive loss (symmetric)
# For a batch of (image, caption) pairs:
#   - Maximize similarity of matched pairs
#   - Minimize similarity of mismatched pairs

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import GradScaler, autocast
import numpy as np
from tqdm import tqdm

# ── 1. Freeze Encoders, Keep Projection Layers Trainable ──────────────────────
print("🔧 Setting up trainable parameters ...\n")

# Freeze everything first
for param in model.parameters():
    param.requires_grad = False

# Unfreeze projection layers only
trainable_layers = []
for name, param in model.named_parameters():
    if any(proj in name for proj in [
        "text_projection", "visual.proj",
        "logit_scale"
    ]):
        param.requires_grad = True
        trainable_layers.append(name)

total_params     = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

print(f"── Trainable Parameter Summary ───────────────────────────────────────")
print(f"   Total parameters     : {total_params/1e6:.1f}M")
print(f"   Trainable parameters : {trainable_params/1e6:.3f}M "
      f"({trainable_params/total_params*100:.2f}%)")
print(f"\n   Trainable layers:")
for name in trainable_layers:
    p = dict(model.named_parameters())[name]
    print(f"      {name:<40} shape: {list(p.shape)}")

# ── 2. Define InfoNCE Contrastive Loss ────────────────────────────────────────
class InfoNCELoss(nn.Module):
    """
    Symmetric InfoNCE loss for image-text contrastive learning.
    Uses the model's learned logit_scale for temperature scaling.
    """
    def __init__(self):
        super().__init__()

    def forward(self, image_features, text_features, logit_scale):
        # Normalize features
        image_features = F.normalize(image_features, dim=-1)
        text_features  = F.normalize(text_features,  dim=-1)

        # Scale similarity matrix
        logit_scale = logit_scale.exp().clamp(max=100)
        logits_per_image = logit_scale * image_features @ text_features.T
        logits_per_text  = logits_per_image.T

        # Ground truth: diagonal is correct pair
        batch_size = image_features.shape[0]
        labels     = torch.arange(batch_size, device=image_features.device)

        # Symmetric cross-entropy loss
        loss_i2t = F.cross_entropy(logits_per_image, labels)
        loss_t2i = F.cross_entropy(logits_per_text,  labels)
        loss     = (loss_i2t + loss_t2i) / 2.0

        return loss

criterion = InfoNCELoss()
print(f"\n✅ InfoNCE contrastive loss defined.")

# ── 3. Define Dataset ──────────────────────────────────────────────────────────
class BanglaRetrievalDataset(Dataset):
    """
    Returns one (image_tensor, caption_normalized) pair per item.
    One caption is sampled randomly per image per epoch.
    """
    def __init__(self, df, dataset_root, preprocess, tokenizer):
        # One row per unique image — sample one caption per image
        self.df          = df.copy()
        self.dataset_root= dataset_root
        self.preprocess  = preprocess
        self.tokenizer   = tokenizer

        # Group captions by image_path for random sampling
        self.img_paths   = df["image_path"].unique().tolist()
        self.img_to_caps = df.groupby("image_path")["caption_normalized"].apply(list).to_dict()

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        img_path = self.img_paths[idx]
        full_path= os.path.join(self.dataset_root, img_path)

        # Load image
        try:
            image = self.preprocess(PILImage.open(full_path).convert("RGB"))
        except:
            image = torch.zeros(3, 224, 224)

        # Randomly sample one caption for this image
        caption = np.random.choice(self.img_to_caps[img_path])

        return image, caption

# ── 4. Create DataLoaders ──────────────────────────────────────────────────────
BATCH_SIZE  = 128
NUM_WORKERS = 2

train_dataset = BanglaRetrievalDataset(
    df_train, DATASET_ROOT, preprocess_train, tokenizer
)
val_dataset   = BanglaRetrievalDataset(
    df_val, DATASET_ROOT, preprocess_val, tokenizer
)

train_loader  = DataLoader(
    train_dataset, batch_size=BATCH_SIZE,
    shuffle=True, num_workers=NUM_WORKERS,
    pin_memory=True, drop_last=True
)
val_loader    = DataLoader(
    val_dataset, batch_size=BATCH_SIZE,
    shuffle=False, num_workers=NUM_WORKERS,
    pin_memory=True, drop_last=False
)

print(f"\n── DataLoader Summary ────────────────────────────────────────────────")
print(f"   Train images    : {len(train_dataset):,}")
print(f"   Val images      : {len(val_dataset):,}")
print(f"   Train batches   : {len(train_loader):,}")
print(f"   Val batches     : {len(val_loader):,}")
print(f"   Batch size      : {BATCH_SIZE}")

# ── 5. Optimizer & Scheduler ──────────────────────────────────────────────────
LEARNING_RATE = 1e-4
NUM_EPOCHS    = 5
WARMUP_STEPS  = 100

optimizer = torch.optim.AdamW(
    [p for p in model.parameters() if p.requires_grad],
    lr=LEARNING_RATE, weight_decay=0.01
)

total_steps = NUM_EPOCHS * len(train_loader)
scheduler   = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer, T_max=total_steps - WARMUP_STEPS, eta_min=1e-6
)
scaler      = GradScaler()   # Mixed precision

print(f"\n── Optimizer Summary ─────────────────────────────────────────────────")
print(f"   Optimizer       : AdamW")
print(f"   Learning rate   : {LEARNING_RATE}")
print(f"   Epochs          : {NUM_EPOCHS}")
print(f"   Total steps     : {total_steps:,}")
print(f"   Warmup steps    : {WARMUP_STEPS}")
print(f"   Scheduler       : CosineAnnealingLR")
print(f"   Mixed precision : Yes (GradScaler)")
print(f"\n✅ Fine-tuning setup complete.")

# %% Notebook cell 37
# ── Cell 9.1 Fix: Check & Add Text Projection ─────────────────────────────────
# The text_projection layer was not found under that name in this model.
# Let's inspect the actual parameter names to find it.

print("🔍 Inspecting all model parameter names ...\n")

# Show all parameter names and shapes
all_params = []
for name, param in model.named_parameters():
    all_params.append((name, list(param.shape), param.numel()))

# Print parameters that look like projection/head layers
print("── Projection-related parameters ────────────────────────────────────")
for name, shape, numel in all_params:
    if any(kw in name.lower() for kw in [
        "proj", "head", "logit", "scale", "fc", "linear"
    ]):
        print(f"   {name:<50} shape: {shape}  params: {numel:,}")

print(f"\n── ALL parameter names ───────────────────────────────────────────────")
for name, shape, numel in all_params:
    print(f"   {name:<50} shape: {shape}")

# %% Notebook cell 38
# ── Cell 9.1 Fix 2: Correct Trainable Layers & Rebuild Optimizer ──────────────
# Confirmed projection layer names from inspection:
#   visual.proj          → [768, 512]  image projection
#   text.proj.0.weight   → [640, 768]  text projection layer 1
#   text.proj.2.weight   → [512, 640]  text projection layer 2
#   logit_scale          → []          temperature parameter

# ── 1. Reset: Freeze All Parameters ──────────────────────────────────────────
for param in model.parameters():
    param.requires_grad = False

# ── 2. Unfreeze Correct Projection Layers ────────────────────────────────────
TRAINABLE_NAMES = [
    "logit_scale",
    "visual.proj",
    "text.proj.0.weight",
    "text.proj.2.weight",
]

for name, param in model.named_parameters():
    if name in TRAINABLE_NAMES:
        param.requires_grad = True

# ── 3. Verify ─────────────────────────────────────────────────────────────────
total_params     = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

print("── Updated Trainable Parameter Summary ───────────────────────────────")
for name, param in model.named_parameters():
    if param.requires_grad:
        print(f"   ✅ {name:<40} shape: {list(param.shape)}  "
              f"params: {param.numel():,}")

print(f"\n   Total parameters     : {total_params/1e6:.1f}M")
print(f"   Trainable parameters : {trainable_params/1e6:.3f}M "
      f"({trainable_params/total_params*100:.2f}%)")

# ── 4. Rebuild Optimizer with Correct Parameters ──────────────────────────────
LEARNING_RATE = 1e-4
NUM_EPOCHS    = 5
WARMUP_STEPS  = 100

optimizer = torch.optim.AdamW(
    [p for p in model.parameters() if p.requires_grad],
    lr=LEARNING_RATE, weight_decay=0.01
)

total_steps = NUM_EPOCHS * len(train_loader)
scheduler   = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer, T_max=total_steps - WARMUP_STEPS, eta_min=1e-6
)
scaler = torch.cuda.amp.GradScaler()

print(f"\n✅ Optimizer rebuilt with correct trainable parameters.")
print(f"   Total training steps : {total_steps:,}")

# %% Notebook cell 39
# ── Cell 9.2: Training Loop ───────────────────────────────────────────────────
# Fine-tune projection layers with InfoNCE contrastive loss.
# Tracks train loss, val loss per epoch and saves best checkpoint.

import time

# ── 1. Training History Storage ───────────────────────────────────────────────
history = {
    "epoch"      : [],
    "train_loss" : [],
    "val_loss"   : [],
    "lr"         : [],
    "epoch_time" : [],
}

best_val_loss   = float("inf")
best_checkpoint = os.path.join(DIR_MODELS, "best_model.pt")
last_checkpoint = os.path.join(DIR_MODELS, "last_model.pt")

print("🚀 Starting fine-tuning ...\n")
print(f"   Epochs        : {NUM_EPOCHS}")
print(f"   Train batches : {len(train_loader):,}")
print(f"   Val batches   : {len(val_loader):,}")
print(f"   Batch size    : {BATCH_SIZE}")
print(f"   Device        : {DEVICE}\n")
print("─" * 65)

for epoch in range(1, NUM_EPOCHS + 1):
    epoch_start = time.time()

    # ── Train Phase ───────────────────────────────────────────────────────────
    model.train()
    train_losses = []
    step         = (epoch - 1) * len(train_loader)

    train_bar = tqdm(train_loader,
                     desc=f"Epoch {epoch}/{NUM_EPOCHS} [Train]",
                     leave=True)

    for images, captions in train_bar:
        # Tokenize captions
        tokens = tokenizer(list(captions)).to(DEVICE)
        images = images.to(DEVICE)

        optimizer.zero_grad()

        with torch.cuda.amp.autocast():
            image_features = model.encode_image(images)
            text_features  = model.encode_text(tokens)
            loss = criterion(
                image_features, text_features, model.logit_scale
            )

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad], 1.0
        )
        scaler.step(optimizer)
        scaler.update()

        # Warmup: linear LR ramp for first WARMUP_STEPS
        step += 1
        if step <= WARMUP_STEPS:
            for pg in optimizer.param_groups:
                pg["lr"] = LEARNING_RATE * step / WARMUP_STEPS
        else:
            scheduler.step()

        train_losses.append(loss.item())
        train_bar.set_postfix({
            "loss": f"{loss.item():.4f}",
            "lr"  : f"{optimizer.param_groups[0]['lr']:.2e}"
        })

    avg_train_loss = np.mean(train_losses)

    # ── Validation Phase ──────────────────────────────────────────────────────
    model.eval()
    val_losses = []

    val_bar = tqdm(val_loader,
                   desc=f"Epoch {epoch}/{NUM_EPOCHS} [Val]  ",
                   leave=True)

    with torch.no_grad():
        for images, captions in val_bar:
            tokens = tokenizer(list(captions)).to(DEVICE)
            images = images.to(DEVICE)

            with torch.cuda.amp.autocast():
                image_features = model.encode_image(images)
                text_features  = model.encode_text(tokens)
                loss = criterion(
                    image_features, text_features, model.logit_scale
                )

            val_losses.append(loss.item())
            val_bar.set_postfix({"val_loss": f"{loss.item():.4f}"})

    avg_val_loss  = np.mean(val_losses)
    epoch_time    = time.time() - epoch_start
    current_lr    = optimizer.param_groups[0]["lr"]

    # ── Save Best Checkpoint ──────────────────────────────────────────────────
    if avg_val_loss < best_val_loss:
        best_val_loss = avg_val_loss
        torch.save({
            "epoch"           : epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state" : optimizer.state_dict(),
            "val_loss"        : best_val_loss,
            "train_loss"      : avg_train_loss,
        }, best_checkpoint)
        improved = "✅ Best"
    else:
        improved = ""

    # Save last checkpoint every epoch
    torch.save({
        "epoch"           : epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state" : optimizer.state_dict(),
        "val_loss"        : avg_val_loss,
    }, last_checkpoint)

    # ── Log Epoch ─────────────────────────────────────────────────────────────
    history["epoch"].append(epoch)
    history["train_loss"].append(avg_train_loss)
    history["val_loss"].append(avg_val_loss)
    history["lr"].append(current_lr)
    history["epoch_time"].append(round(epoch_time, 1))

    print(f"\nEpoch {epoch}/{NUM_EPOCHS} | "
          f"Train Loss: {avg_train_loss:.4f} | "
          f"Val Loss: {avg_val_loss:.4f} | "
          f"LR: {current_lr:.2e} | "
          f"Time: {epoch_time/60:.1f}m  {improved}")
    print("─" * 65)

# ── 2. Save Training History ──────────────────────────────────────────────────
history_df   = pd.DataFrame(history)
history_path = os.path.join(DIR_TABLES, "15_training_history.csv")
history_df.to_csv(history_path, index=False)
print(f"\n✅ Training history saved → {history_path}")
print(f"✅ Best checkpoint saved  → {best_checkpoint}")
print(f"   Best val loss          : {best_val_loss:.4f}")
print(f"\n── Training Summary ──────────────────────────────────────────────────")
print(history_df.to_string(index=False))

# %% Notebook cell 40
# ── Cell 9.3: Plot Training Curves ────────────────────────────────────────────
# Visualize train/val loss curves and learning rate schedule.
# This becomes a figure in the paper's methodology/experiments section.

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle("Fine-Tuning Training Curves — xlm-roberta-base-ViT-B-32",
             fontsize=14, fontweight="bold", y=1.02)

epochs = history["epoch"]

# ── 1. Loss Curves ────────────────────────────────────────────────────────────
axes[0].plot(epochs, history["train_loss"],
             marker="o", linewidth=2, markersize=7,
             color="#1565C0", label="Train Loss")
axes[0].plot(epochs, history["val_loss"],
             marker="s", linewidth=2, markersize=7,
             color="#C62828", label="Val Loss")

# Mark best epoch
best_epoch = history["val_loss"].index(min(history["val_loss"])) + 1
best_val   = min(history["val_loss"])
axes[0].axvline(x=best_epoch, color="green", linestyle="--",
                linewidth=1.2, alpha=0.7, label=f"Best Epoch ({best_epoch})")
axes[0].scatter([best_epoch], [best_val],
                color="green", s=120, zorder=5)
axes[0].annotate(f"  Best: {best_val:.4f}",
                 xy=(best_epoch, best_val),
                 fontsize=9, color="green", fontweight="bold")

axes[0].set_title("Train & Validation Loss")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("InfoNCE Loss")
axes[0].set_xticks(epochs)
axes[0].legend(fontsize=10)
axes[0].grid(linestyle="--", alpha=0.5)
axes[0].set_axisbelow(True)

# Add value annotations on points
for e, tl, vl in zip(epochs, history["train_loss"], history["val_loss"]):
    axes[0].annotate(f"{tl:.3f}", (e, tl),
                     textcoords="offset points", xytext=(0, 8),
                     ha="center", fontsize=8, color="#1565C0")
    axes[0].annotate(f"{vl:.3f}", (e, vl),
                     textcoords="offset points", xytext=(0, -14),
                     ha="center", fontsize=8, color="#C62828")

# ── 2. Learning Rate Schedule ─────────────────────────────────────────────────
axes[1].plot(epochs, history["lr"],
             marker="D", linewidth=2, markersize=7,
             color="#6A1B9A", label="Learning Rate")
axes[1].set_title("Learning Rate Schedule")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Learning Rate")
axes[1].set_xticks(epochs)
axes[1].ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
axes[1].legend(fontsize=10)
axes[1].grid(linestyle="--", alpha=0.5)
axes[1].set_axisbelow(True)

for e, lr in zip(epochs, history["lr"]):
    axes[1].annotate(f"{lr:.1e}", (e, lr),
                     textcoords="offset points", xytext=(0, 8),
                     ha="center", fontsize=8, color="#6A1B9A")

plt.tight_layout()
fig_path = os.path.join(DIR_FIGURES, "fig10_training_curves.png")
plt.savefig(fig_path, dpi=150, bbox_inches="tight")
plt.savefig(os.path.join(DIR_PAPER, "fig10_training_curves.pdf"),
            bbox_inches="tight")
plt.show()
print(f"✅ Figure saved → {fig_path}")

# ── 3. Save Training Config for Paper ─────────────────────────────────────────
train_config = {
    "Model"              : "xlm-roberta-base-ViT-B-32",
    "Pretrained on"      : "laion5b_s13b_b90k",
    "Frozen layers"      : "ViT image encoder + XLM-RoBERTa text encoder",
    "Trainable layers"   : "visual.proj, text.proj.0, text.proj.2, logit_scale",
    "Trainable params"   : "1.212M (0.33%)",
    "Total params"       : "366.1M",
    "Batch size"         : BATCH_SIZE,
    "Epochs"             : NUM_EPOCHS,
    "Optimizer"          : "AdamW",
    "Learning rate"      : LEARNING_RATE,
    "LR schedule"        : "Linear warmup + CosineAnnealingLR",
    "Warmup steps"       : WARMUP_STEPS,
    "Loss function"      : "Symmetric InfoNCE",
    "Mixed precision"    : "Yes (torch.cuda.amp)",
    "Gradient clipping"  : 1.0,
    "Best epoch"         : best_epoch,
    "Best val loss"      : round(best_val, 4),
    "Final train loss"   : round(history["train_loss"][-1], 4),
}

config_df   = pd.DataFrame(train_config.items(), columns=["Setting", "Value"])
config_path = os.path.join(DIR_TABLES, "16_training_config.csv")
config_df.to_csv(config_path, index=False)
print(f"✅ Training config saved → {config_path}")

# %% Notebook cell 41
# ── Fix Cell: Load Checkpoint with weights_only=False ─────────────────────────
# PyTorch 2.6+ changed default weights_only=True which blocks numpy scalars.
# Safe to use False here since we saved this checkpoint ourselves.

print("📂 Loading best fine-tuned checkpoint ...")
checkpoint = torch.load(best_checkpoint, map_location=DEVICE, weights_only=False)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()
print(f"   Loaded from epoch : {checkpoint['epoch']}")
print(f"   Best val loss     : {checkpoint['val_loss']:.4f}")
print(f"✅ Checkpoint loaded successfully.")

# ── Recompute Test Image Embeddings ───────────────────────────────────────────
print("\n🔄 Recomputing test image embeddings with fine-tuned model ...")
ft_img_embs_list = []

with torch.no_grad():
    for i in tqdm(range(0, len(test_unique_imgs), 128),
                  desc="Fine-tuned image embeddings"):
        batch_paths = test_unique_imgs["full_path"].tolist()[i:i+128]
        images = []
        for path in batch_paths:
            try:
                img = PILImage.open(path).convert("RGB")
                images.append(preprocess_val(img))
            except:
                images.append(torch.zeros(3, 224, 224))

        image_tensor = torch.stack(images).to(DEVICE)
        with torch.cuda.amp.autocast():
            feats = model.encode_image(image_tensor)
            feats = feats / feats.norm(dim=-1, keepdim=True)
        ft_img_embs_list.append(feats.cpu())

ft_img_embs_t = torch.cat(ft_img_embs_list, dim=0)
print(f"   Fine-tuned image embeddings : {ft_img_embs_t.shape}")

# ── Recompute Test Text Embeddings ────────────────────────────────────────────
print("\n🔄 Recomputing test text embeddings with fine-tuned model ...")
ft_txt_embs_list = []
test_captions    = df_test["caption_normalized"].tolist()

with torch.no_grad():
    for i in tqdm(range(0, len(test_captions), 512),
                  desc="Fine-tuned text embeddings"):
        batch  = test_captions[i:i+512]
        tokens = tokenizer(batch).to(DEVICE)
        with torch.cuda.amp.autocast():
            feats = model.encode_text(tokens)
            feats = feats / feats.norm(dim=-1, keepdim=True)
        ft_txt_embs_list.append(feats.cpu())

ft_txt_embs_t = torch.cat(ft_txt_embs_list, dim=0)
print(f"   Fine-tuned text embeddings  : {ft_txt_embs_t.shape}")

# ── Verify L2 Norms ───────────────────────────────────────────────────────────
img_norms = ft_img_embs_t[:100].norm(dim=-1)
txt_norms = ft_txt_embs_t[:100].norm(dim=-1)
print(f"\n── L2 Norm Check ─────────────────────────────────────────────────────")
print(f"   Image norms: min={img_norms.min():.4f} max={img_norms.max():.4f}")
print(f"   Text norms : min={txt_norms.min():.4f} max={txt_norms.max():.4f}")

# ── Save Fine-Tuned Test Embeddings ───────────────────────────────────────────
np.save(os.path.join(DIR_EMBEDDINGS, "ft_test_image_embeddings.npy"),
        ft_img_embs_t.numpy())
np.save(os.path.join(DIR_EMBEDDINGS, "ft_test_text_embeddings.npy"),
        ft_txt_embs_t.numpy())
print(f"\n✅ Fine-tuned test embeddings saved to disk.")

