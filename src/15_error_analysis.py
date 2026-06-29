"""
Notebook section 15: Error Analysis

Generated from banglacaption40k-xai-retrieval-benchmark.ipynb. Run from the repository root.
Notebook-only shell and magic commands are preserved as comments.
"""

# %% Notebook cell 56
# ── Cell 15.1: Error Analysis ─────────────────────────────────────────────────
# Identify and visualize failure cases in retrieval:
# 1. Images where correct caption is NOT in top-10 (hard failures)
# 2. Cases where heatmap highlights wrong regions
# 3. Cross-source failure patterns

print("🔍 Running error analysis ...")

# ── 1. Find Hard Failure Cases (correct caption rank > 50) ────────────────────
print("\n── Finding hard failure cases ────────────────────────────────────────")

EVAL_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Compute per-image ranks using fine-tuned embeddings
failure_cases = []
success_cases = []

sample_size = 500  # analyze first 500 test images
sample_imgs = list(i2t_query_to_gt.keys())[:sample_size]

for img_idx in tqdm(sample_imgs, desc="Computing per-image ranks"):
    img_emb   = ft_img_embs_t[img_idx].unsqueeze(0).to(EVAL_DEVICE)
    sims      = torch.mm(img_emb,
                         ft_txt_embs_t.to(EVAL_DEVICE).T).squeeze()
    ranked    = torch.argsort(sims, descending=True).cpu().numpy()
    gt_caps   = i2t_query_to_gt[img_idx]

    best_rank = len(ranked) + 1
    for gt_idx in gt_caps:
        pos = np.where(ranked == gt_idx)[0]
        if len(pos) > 0:
            best_rank = min(best_rank, int(pos[0]) + 1)

    entry = {
        "img_local_idx" : img_idx,
        "best_rank"     : best_rank,
        "image_path"    : test_unique_imgs.iloc[img_idx]["image_path"],
        "full_path"     : test_unique_imgs.iloc[img_idx]["full_path"],
        "source"        : test_unique_imgs.iloc[img_idx]["source"],
        "top1_cap_idx"  : int(ranked[0]),
        "gt_cap_idx"    : gt_caps[0],
        "top1_sim"      : float(sims[ranked[0]].cpu()),
        "gt_sim"        : float(sims[gt_caps[0]].cpu()),
    }

    if best_rank > 50:
        failure_cases.append(entry)
    elif best_rank == 1:
        success_cases.append(entry)

print(f"   Analyzed        : {sample_size} images")
print(f"   Hard failures   : {len(failure_cases)} (rank > 50)")
print(f"   Perfect (R@1)   : {len(success_cases)} (rank = 1)")
print(f"   Failure rate    : {len(failure_cases)/sample_size*100:.1f}%")
print(f"   Success rate    : {len(success_cases)/sample_size*100:.1f}%")

# ── 2. Failure breakdown by source ────────────────────────────────────────────
print("\n── Failure Breakdown by Source ───────────────────────────────────────")
fail_df = pd.DataFrame(failure_cases)
if len(fail_df) > 0:
    print(fail_df["source"].value_counts())

# ── 3. Plot Failure vs Success Cases ──────────────────────────────────────────
N_SHOW = 3  # show 3 failure + 3 success cases

fig, axes = plt.subplots(2, N_SHOW, figsize=(15, 10))
fig.suptitle("Error Analysis — Retrieval Success vs Failure Cases",
             fontsize=13, fontweight="bold", y=1.01)

for col, (case, label, color) in enumerate([
    (success_cases[:N_SHOW], "SUCCESS", "#1B5E20"),
    (failure_cases[:N_SHOW], "FAILURE", "#B71C1C"),
]):
    row = 0 if label == "SUCCESS" else 1

    for idx, entry in enumerate(case[:N_SHOW]):
        ax = axes[row, idx]

        # Load image
        try:
            img = PILImage.open(entry["full_path"]).convert("RGB")
            ax.imshow(img)
        except:
            ax.text(0.5, 0.5, "N/A", ha="center", va="center")
        ax.axis("off")

        # Get captions
        gt_cap   = df_test.iloc[entry["gt_cap_idx"]]["caption_normalized"]
        top1_cap = df_test.iloc[entry["top1_cap_idx"]]["caption_normalized"]
        src      = entry["source"]

        short_gt   = gt_cap[:40]   + "..." if len(gt_cap)   > 40 else gt_cap
        short_top1 = top1_cap[:40] + "..." if len(top1_cap) > 40 else top1_cap

        title = (
            f"[{label}] [{src.upper()}]  Rank={entry['best_rank']}\n"
            f"GT:   {short_gt}\n"
            f"Top1: {short_top1}"
        )

        ax.set_title(
            title, fontsize=6.5,
            color=color,
            fontweight="bold",
            fontproperties=font_prop,
            pad=3
        )

        for spine in ax.spines.values():
            spine.set_edgecolor(color)
            spine.set_linewidth(2.5)
            spine.set_visible(True)

# Row labels
axes[0, 0].set_ylabel("SUCCESS\n(Rank=1)", fontsize=11,
                       fontweight="bold", color="#1B5E20")
axes[1, 0].set_ylabel("FAILURE\n(Rank>50)", fontsize=11,
                       fontweight="bold", color="#B71C1C")

plt.tight_layout()
fig_path = os.path.join(DIR_ERRORS, "fig18_error_analysis.png")
plt.savefig(fig_path, dpi=150, bbox_inches="tight")
plt.savefig(os.path.join(DIR_PAPER, "fig18_error_analysis.pdf"),
            bbox_inches="tight")
plt.show()
print(f"✅ Figure saved → {fig_path}")

# ── 4. Rank Distribution Plot ─────────────────────────────────────────────────
all_ranks = []
for img_idx in tqdm(sample_imgs, desc="Computing rank distribution"):
    img_emb = ft_img_embs_t[img_idx].unsqueeze(0).to(EVAL_DEVICE)
    sims    = torch.mm(img_emb,
                       ft_txt_embs_t.to(EVAL_DEVICE).T).squeeze()
    ranked  = torch.argsort(sims, descending=True).cpu().numpy()
    gt_caps = i2t_query_to_gt[img_idx]
    best_rank = min(
        [int(np.where(ranked == g)[0][0]) + 1
         for g in gt_caps if len(np.where(ranked == g)[0]) > 0],
        default=len(ranked) + 1
    )
    all_ranks.append(best_rank)

fig2, ax2 = plt.subplots(figsize=(10, 4))
ax2.hist(all_ranks, bins=50, color="#5C6BC0",
         edgecolor="white", linewidth=0.4, alpha=0.85)
ax2.axvline(np.median(all_ranks), color="red", linestyle="--",
            linewidth=1.5,
            label=f"Median Rank = {int(np.median(all_ranks))}")
ax2.axvline(10, color="green", linestyle="--", linewidth=1.5,
            label="Rank 10 cutoff")
ax2.set_title("Rank Distribution — Fine-Tuned I→T Retrieval (n=500)",
              fontsize=12, fontweight="bold")
ax2.set_xlabel("Rank of Correct Caption")
ax2.set_ylabel("Number of Images")
ax2.set_xlim(0, 200)
ax2.legend(fontsize=10)
ax2.grid(axis="y", linestyle="--", alpha=0.4)
ax2.set_axisbelow(True)

# Annotate R@1, R@5, R@10
for k, color in [(1, "#1B5E20"), (5, "#2E7D32"), (10, "#388E3C")]:
    count = sum(r <= k for r in all_ranks)
    pct   = count / len(all_ranks) * 100
    ax2.annotate(f"R@{k}={pct:.1f}%",
                 xy=(k, 0), xytext=(k + 5, ax2.get_ylim()[1] * 0.7),
                 fontsize=9, color=color, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=color))

plt.tight_layout()
fig2_path = os.path.join(DIR_ERRORS, "fig19_rank_distribution.png")
plt.savefig(fig2_path, dpi=150, bbox_inches="tight")
plt.savefig(os.path.join(DIR_PAPER, "fig19_rank_distribution.pdf"),
            bbox_inches="tight")
plt.show()
print(f"✅ Figure saved → {fig2_path}")

# ── 5. Save Error Analysis Summary ────────────────────────────────────────────
error_summary = {
    "Analyzed images"    : sample_size,
    "Hard failures (>50)": len(failure_cases),
    "Perfect R@1"        : len(success_cases),
    "Failure rate %"     : round(len(failure_cases)/sample_size*100, 1),
    "Success rate %"     : round(len(success_cases)/sample_size*100, 1),
    "Median rank"        : int(np.median(all_ranks)),
}
error_df   = pd.DataFrame(error_summary.items(),
                           columns=["Metric", "Value"])
error_path = os.path.join(DIR_TABLES, "23_error_analysis_summary.csv")
error_df.to_csv(error_path, index=False)
print(f"✅ Error analysis summary saved → {error_path}")
print(f"\n── Error Analysis Summary ────────────────────────────────────────────")
for k, v in error_summary.items():
    print(f"   {k:<30}: {v}")

# %% Notebook cell 57
# ── Fix Cell: Balanced Error Analysis Sample ──────────────────────────────────
# Ensure we sample images from all three sources for error analysis

print("🔍 Running balanced error analysis ...")

# ── 1. Sample balanced across sources ─────────────────────────────────────────
N_PER_SOURCE = 150  # 150 × 3 = 450 total

balanced_indices = []
for src in ["biboron", "bnature", "bornon"]:
    src_indices = [
        i for i in i2t_query_to_gt.keys()
        if test_unique_imgs.iloc[i]["source"] == src
    ]
    sampled = np.random.RandomState(SEED).choice(
        src_indices,
        size=min(N_PER_SOURCE, len(src_indices)),
        replace=False
    ).tolist()
    balanced_indices.extend(sampled)

print(f"   Total balanced samples : {len(balanced_indices)}")

# ── 2. Compute ranks for balanced sample ──────────────────────────────────────
failure_cases = []
success_cases = []

for img_idx in tqdm(balanced_indices, desc="Computing per-image ranks"):
    img_emb   = ft_img_embs_t[img_idx].unsqueeze(0).to(EVAL_DEVICE)
    sims      = torch.mm(img_emb,
                         ft_txt_embs_t.to(EVAL_DEVICE).T).squeeze()
    ranked    = torch.argsort(sims, descending=True).cpu().numpy()
    gt_caps   = i2t_query_to_gt[img_idx]

    best_rank = len(ranked) + 1
    for gt_idx in gt_caps:
        pos = np.where(ranked == gt_idx)[0]
        if len(pos) > 0:
            best_rank = min(best_rank, int(pos[0]) + 1)

    entry = {
        "img_local_idx" : img_idx,
        "best_rank"     : best_rank,
        "image_path"    : test_unique_imgs.iloc[img_idx]["image_path"],
        "full_path"     : test_unique_imgs.iloc[img_idx]["full_path"],
        "source"        : test_unique_imgs.iloc[img_idx]["source"],
        "top1_cap_idx"  : int(ranked[0]),
        "gt_cap_idx"    : gt_caps[0],
        "top1_sim"      : float(sims[ranked[0]].cpu()),
        "gt_sim"        : float(sims[gt_caps[0]].cpu()),
    }

    if best_rank > 50:
        failure_cases.append(entry)
    elif best_rank == 1:
        success_cases.append(entry)

print(f"\n   Hard failures (rank>50) : {len(failure_cases)}")
print(f"   Perfect R@1 (rank=1)    : {len(success_cases)}")

# ── 3. Failure breakdown by source ────────────────────────────────────────────
fail_df = pd.DataFrame(failure_cases)
succ_df = pd.DataFrame(success_cases)

print(f"\n── Failure Breakdown by Source ───────────────────────────────────────")
print(fail_df["source"].value_counts())
print(f"\n── Success Breakdown by Source ───────────────────────────────────────")
print(succ_df["source"].value_counts())

# ── 4. Pick diverse examples (one per source for each) ───────────────────────
diverse_failures = []
diverse_successes = []
for src in ["biboron", "bnature", "bornon"]:
    src_fail = fail_df[fail_df["source"] == src]
    src_succ = succ_df[succ_df["source"] == src]
    if len(src_fail) > 0:
        diverse_failures.append(src_fail.iloc[0].to_dict())
    if len(src_succ) > 0:
        diverse_successes.append(src_succ.iloc[0].to_dict())

print(f"\n   Diverse failures (1/src) : {len(diverse_failures)}")
print(f"   Diverse successes (1/src): {len(diverse_successes)}")

# ── 5. Plot Failure vs Success ────────────────────────────────────────────────
N_SHOW = min(3, min(len(diverse_failures), len(diverse_successes)))

fig, axes = plt.subplots(2, N_SHOW, figsize=(15, 10))
fig.suptitle("Error Analysis — Retrieval Success vs Failure Cases\n"
             "(One example per source)",
             fontsize=13, fontweight="bold", y=1.01)

for row, (cases, label, color) in enumerate([
    (diverse_successes, "SUCCESS (Rank=1)",  "#1B5E20"),
    (diverse_failures,  "FAILURE (Rank>50)", "#B71C1C"),
]):
    for col, entry in enumerate(cases[:N_SHOW]):
        ax  = axes[row, col]
        src = entry["source"]
        try:
            img = PILImage.open(entry["full_path"]).convert("RGB")
            ax.imshow(img)
        except:
            ax.text(0.5, 0.5, "N/A", ha="center", va="center")
        ax.axis("off")

        gt_cap   = df_test.iloc[entry["gt_cap_idx"]]["caption_normalized"]
        top1_cap = df_test.iloc[entry["top1_cap_idx"]]["caption_normalized"]
        short_gt   = gt_cap[:42]   + "..." if len(gt_cap)   > 42 else gt_cap
        short_top1 = top1_cap[:42] + "..." if len(top1_cap) > 42 else top1_cap

        ax.set_title(
            f"[{label}] [{src.upper()}]  Rank={entry['best_rank']}\n"
            f"GT:   {short_gt}\n"
            f"Top1: {short_top1}",
            fontsize=6.5, color=color,
            fontweight="bold",
            fontproperties=font_prop, pad=3
        )
        for spine in ax.spines.values():
            spine.set_edgecolor(color)
            spine.set_linewidth(2.5)
            spine.set_visible(True)

axes[0, 0].set_ylabel("SUCCESS\n(Rank=1)", fontsize=11,
                       fontweight="bold", color="#1B5E20")
axes[1, 0].set_ylabel("FAILURE\n(Rank>50)", fontsize=11,
                       fontweight="bold", color="#B71C1C")

plt.tight_layout()
fig_path = os.path.join(DIR_ERRORS, "fig18_error_analysis.png")
plt.savefig(fig_path, dpi=150, bbox_inches="tight")
plt.savefig(os.path.join(DIR_PAPER, "fig18_error_analysis.pdf"),
            bbox_inches="tight")
plt.show()
print(f"✅ Figure saved → {fig_path}")

# %% Notebook cell 58
# ── Cell 15.2: Final Results Summary ──────────────────────────────────────────
# Compile all experiment results into one master summary for the paper.

print("📊 Compiling final results summary ...\n")

# ── 1. Master Results Table ───────────────────────────────────────────────────
all_results = pd.read_csv(
    os.path.join(DIR_TABLES, "00_all_results_tracker.csv")
)

print("── All Retrieval Results ─────────────────────────────────────────────")
print(all_results[[
    "Setting", "Direction", "R@1", "R@5", "R@10", "MedianRank", "MeanRank"
]].to_string(index=False))

# ── 2. Source-Wise Results ────────────────────────────────────────────────────
print("\n── Source-Wise Results (Fine-Tuned) ──────────────────────────────────")
src_df = pd.read_csv(os.path.join(DIR_TABLES, "19_sourcewise_results.csv"))
print(src_df[[
    "Source", "Test Images", "I2T R@1", "I2T R@5", "I2T R@10",
    "T2I R@1", "T2I R@5", "T2I R@10"
]].to_string(index=False))

# ── 3. Training Summary ───────────────────────────────────────────────────────
print("\n── Training Summary ──────────────────────────────────────────────────")
hist_df = pd.read_csv(os.path.join(DIR_TABLES, "15_training_history.csv"))
print(hist_df.to_string(index=False))

# ── 4. Faithfulness Summary ───────────────────────────────────────────────────
print("\n── XAI Faithfulness Summary ──────────────────────────────────────────")
faith_df = pd.read_csv(os.path.join(DIR_TABLES, "22_faithfulness_summary.csv"))
print(faith_df.to_string(index=False))

# ── 5. List All Saved Outputs ─────────────────────────────────────────────────
print("\n── All Saved Files ───────────────────────────────────────────────────")
print("\n   TABLES:")
for f in sorted(os.listdir(DIR_TABLES)):
    size = os.path.getsize(os.path.join(DIR_TABLES, f)) / 1024
    print(f"      {f:<50} {size:.1f} KB")

print("\n   FIGURES:")
for f in sorted(os.listdir(DIR_FIGURES)):
    fpath = os.path.join(DIR_FIGURES, f)
    if os.path.isfile(fpath):
        size = os.path.getsize(fpath) / 1024
        print(f"      {f:<50} {size:.1f} KB")

print("\n   PAPER-READY (PDF + PNG):")
for f in sorted(os.listdir(DIR_PAPER)):
    size = os.path.getsize(os.path.join(DIR_PAPER, f)) / 1024
    print(f"      {f:<50} {size:.1f} KB")

print("\n   XAI HEATMAPS:")
for f in sorted(os.listdir(DIR_XAI)):
    fpath = os.path.join(DIR_XAI, f)
    if os.path.isfile(fpath):
        size = os.path.getsize(fpath) / 1024
        print(f"      {f:<50} {size:.1f} KB")

print("\n   ERROR ANALYSIS:")
for f in sorted(os.listdir(DIR_ERRORS)):
    fpath = os.path.join(DIR_ERRORS, f)
    if os.path.isfile(fpath):
        size = os.path.getsize(fpath) / 1024
        print(f"      {f:<50} {size:.1f} KB")

print("\n   MODELS:")
for f in sorted(os.listdir(DIR_MODELS)):
    size = os.path.getsize(os.path.join(DIR_MODELS, f)) / 1024 / 1024
    print(f"      {f:<50} {size:.1f} MB")

print("\n   EMBEDDINGS:")
for f in sorted(os.listdir(DIR_EMBEDDINGS)):
    size = os.path.getsize(os.path.join(DIR_EMBEDDINGS, f)) / 1024 / 1024
    print(f"      {f:<50} {size:.1f} MB")

# ── 6. Final Paper-Ready Summary Figure ───────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle("BanglaCaption40K — Complete Experiment Results Summary",
             fontsize=14, fontweight="bold", y=1.02)

# Panel 1: Zero-Shot vs Fine-Tuned I→T
metrics = ["R@1", "R@5", "R@10"]
x       = np.arange(len(metrics))
w       = 0.35
axes[0].bar(x - w/2,
            [i2t_metrics["R@1"], i2t_metrics["R@5"], i2t_metrics["R@10"]],
            w, color="#90CAF9", edgecolor="#1565C0",
            linewidth=1, label="Zero-Shot")
axes[0].bar(x + w/2,
            [ft_i2t_metrics["R@1"], ft_i2t_metrics["R@5"],
             ft_i2t_metrics["R@10"]],
            w, color="#1565C0", edgecolor="#0D47A1",
            linewidth=1, label="Fine-Tuned")
axes[0].set_title("Image → Text Retrieval", fontsize=11, fontweight="bold")
axes[0].set_xticks(x)
axes[0].set_xticklabels(metrics)
axes[0].set_ylabel("Recall (%)")
axes[0].legend(fontsize=9)
axes[0].grid(axis="y", linestyle="--", alpha=0.4)
axes[0].set_axisbelow(True)
for i, (zs, ft) in enumerate(zip(
    [i2t_metrics["R@1"],  i2t_metrics["R@5"],  i2t_metrics["R@10"]],
    [ft_i2t_metrics["R@1"], ft_i2t_metrics["R@5"], ft_i2t_metrics["R@10"]]
)):
    axes[0].text(i + w/2, ft + 0.5, f"{ft:.1f}%",
                 ha="center", fontsize=8, fontweight="bold", color="#0D47A1")

# Panel 2: Source-wise R@1 comparison
src_names = ["Biboron", "Bnature", "Bornon"]
i2t_r1 = [src_df[src_df["Source"]==s]["I2T R@1"].values[0] for s in src_names]
t2i_r1 = [src_df[src_df["Source"]==s]["T2I R@1"].values[0] for s in src_names]

x2 = np.arange(len(src_names))
axes[1].bar(x2 - w/2, i2t_r1, w,
            color=[SOURCE_COLORS[s.lower()] for s in src_names],
            edgecolor="white", linewidth=0.5, label="I→T R@1", alpha=0.9)
axes[1].bar(x2 + w/2, t2i_r1, w,
            color=[SOURCE_COLORS[s.lower()] for s in src_names],
            edgecolor="black", linewidth=0.8, label="T→I R@1",
            alpha=0.5, hatch="//")
axes[1].set_title("Source-Wise R@1 Performance", fontsize=11, fontweight="bold")
axes[1].set_xticks(x2)
axes[1].set_xticklabels(src_names)
axes[1].set_ylabel("R@1 (%)")
axes[1].legend(fontsize=9)
axes[1].grid(axis="y", linestyle="--", alpha=0.4)
axes[1].set_axisbelow(True)

# Panel 3: Training loss curve
axes[2].plot(hist_df["epoch"], hist_df["train_loss"],
             marker="o", linewidth=2, color="#1565C0", label="Train Loss")
axes[2].plot(hist_df["epoch"], hist_df["val_loss"],
             marker="s", linewidth=2, color="#C62828", label="Val Loss")
axes[2].set_title("Fine-Tuning Loss Curves", fontsize=11, fontweight="bold")
axes[2].set_xlabel("Epoch")
axes[2].set_ylabel("InfoNCE Loss")
axes[2].set_xticks(hist_df["epoch"])
axes[2].legend(fontsize=9)
axes[2].grid(linestyle="--", alpha=0.4)
axes[2].set_axisbelow(True)

plt.tight_layout()
fig_path = os.path.join(DIR_PAPER, "fig20_complete_results_summary.png")
plt.savefig(fig_path, dpi=150, bbox_inches="tight")
plt.savefig(fig_path.replace(".png", ".pdf"), bbox_inches="tight")
plt.show()
print(f"\n✅ Final summary figure saved → {fig_path}")
print("\n🎉 All experiments complete! All outputs saved to /kaggle/working/outputs/")

# %% Notebook cell 59
# ── Cell: Package All Outputs for Download ────────────────────────────────────
# Creates a single ZIP file of all outputs for easy local download.
# Excludes large embedding files and model checkpoints to keep size manageable.
# Separate ZIPs are created for those if needed.

import zipfile
import os
from tqdm import tqdm

# ── 1. Create ZIP of Paper-Ready Outputs (figures + tables) ───────────────────
print("📦 Creating paper-ready outputs ZIP ...")

paper_zip_path = "/kaggle/working/paper_outputs.zip"

with zipfile.ZipFile(paper_zip_path, "w", zipfile.ZIP_DEFLATED) as zipf:

    # Paper-ready figures (PDF + PNG)
    for f in tqdm(sorted(os.listdir(DIR_PAPER)), desc="Paper-ready figures"):
        fpath = os.path.join(DIR_PAPER, f)
        if os.path.isfile(fpath):
            zipf.write(fpath, f"paper_ready/{f}")

    # All figures
    for f in sorted(os.listdir(DIR_FIGURES)):
        fpath = os.path.join(DIR_FIGURES, f)
        if os.path.isfile(fpath):
            zipf.write(fpath, f"figures/{f}")

    # XAI heatmaps
    for f in sorted(os.listdir(DIR_XAI)):
        fpath = os.path.join(DIR_XAI, f)
        if os.path.isfile(fpath):
            zipf.write(fpath, f"figures/xai_heatmaps/{f}")

    # Error analysis figures
    for f in sorted(os.listdir(DIR_ERRORS)):
        fpath = os.path.join(DIR_ERRORS, f)
        if os.path.isfile(fpath):
            zipf.write(fpath, f"figures/error_analysis/{f}")

    # All tables (CSV)
    for f in sorted(os.listdir(DIR_TABLES)):
        fpath = os.path.join(DIR_TABLES, f)
        if os.path.isfile(fpath):
            # Skip master_clean.csv — it's 93MB, not needed locally
            if f != "07_master_clean.csv":
                zipf.write(fpath, f"tables/{f}")

    # Split CSVs
    for f in sorted(os.listdir(DIR_SPLITS)):
        fpath = os.path.join(DIR_SPLITS, f)
        if os.path.isfile(fpath):
            zipf.write(fpath, f"splits/{f}")

    # Model config and training logs
    zipf.write(
        os.path.join(DIR_MODELS, "model_config.json"),
        "models/model_config.json"
    )
    zipf.write(
        os.path.join(OUTPUT_ROOT, "setup_log.json"),
        "setup_log.json"
    )

paper_zip_size = os.path.getsize(paper_zip_path) / 1024 / 1024
print(f"\n✅ Paper outputs ZIP created → {paper_zip_path}")
print(f"   Size : {paper_zip_size:.1f} MB")

# ── 2. Create Separate ZIP for Model Checkpoint ───────────────────────────────
print("\n📦 Creating model checkpoint ZIP ...")
model_zip_path = "/kaggle/working/model_checkpoint.zip"

with zipfile.ZipFile(model_zip_path, "w", zipfile.ZIP_DEFLATED) as zipf:
    zipf.write(best_checkpoint, "best_model.pt")
    zipf.write(
        os.path.join(DIR_MODELS, "model_config.json"),
        "model_config.json"
    )

model_zip_size = os.path.getsize(model_zip_path) / 1024 / 1024
print(f"✅ Model checkpoint ZIP created → {model_zip_path}")
print(f"   Size : {model_zip_size:.1f} MB")

# ── 3. Create Separate ZIP for Embeddings ─────────────────────────────────────
print("\n📦 Creating embeddings ZIP ...")
embed_zip_path = "/kaggle/working/embeddings.zip"

with zipfile.ZipFile(embed_zip_path, "w", zipfile.ZIP_DEFLATED) as zipf:
    for f in tqdm(sorted(os.listdir(DIR_EMBEDDINGS)),
                  desc="Packing embeddings"):
        fpath = os.path.join(DIR_EMBEDDINGS, f)
        if os.path.isfile(fpath):
            zipf.write(fpath, f"embeddings/{f}")

embed_zip_size = os.path.getsize(embed_zip_path) / 1024 / 1024
print(f"✅ Embeddings ZIP created → {embed_zip_path}")
print(f"   Size : {embed_zip_size:.1f} MB")

# ── 4. Summary ────────────────────────────────────────────────────────────────
print(f"\n── Download Summary ──────────────────────────────────────────────────")
print(f"   📄 paper_outputs.zip    : {paper_zip_size:.1f} MB  ← download this first")
print(f"   🤖 model_checkpoint.zip : {model_zip_size:.1f} MB")
print(f"   💾 embeddings.zip       : {embed_zip_size:.1f} MB")
print(f"\n── How to Download ───────────────────────────────────────────────────")
print(f"   1. Go to Kaggle notebook → Output tab (right sidebar)")
print(f"   2. Find the ZIP files under /kaggle/working/")
print(f"   3. Click the download icon next to each file")
print(f"   OR use the Kaggle API:")
print(f"   kaggle kernels output <your-notebook-name> -p ./local_folder")

