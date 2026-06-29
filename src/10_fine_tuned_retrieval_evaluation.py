"""
Notebook section 10: Fine-Tuned Retrieval Evaluation

Generated from banglacaption40k-xai-retrieval-benchmark.ipynb. Run from the repository root.
Notebook-only shell and magic commands are preserved as comments.
"""

# %% Notebook cell 42
# ── Cell 10.2: Fine-Tuned Retrieval Evaluation & Comparison ───────────────────

# ── 1. Run Fine-Tuned Retrieval ───────────────────────────────────────────────
print("── Fine-Tuned Retrieval Evaluation ───────────────────────────────────")
print(f"   Model   : xlm-roberta-base-ViT-B-32 (fine-tuned, epoch 5)")
print(f"   Test images   : {ft_img_embs_t.shape[0]:,}")
print(f"   Test captions : {ft_txt_embs_t.shape[0]:,}\n")

# Image → Text
print("▶ Running Image → Text retrieval (fine-tuned) ...")
ft_i2t_metrics = compute_retrieval_metrics(
    query_embs   = ft_img_embs_t,
    gallery_embs = ft_txt_embs_t,
    query_to_gt  = i2t_query_to_gt,
    direction    = "image-to-text",
    batch_size   = 256,
    device       = EVAL_DEVICE
)
print(f"\n   I→T: R@1={ft_i2t_metrics['R@1']}%  R@5={ft_i2t_metrics['R@5']}%  "
      f"R@10={ft_i2t_metrics['R@10']}%  "
      f"MedianRank={ft_i2t_metrics['MedianRank']}  "
      f"MeanRank={ft_i2t_metrics['MeanRank']}")

# Text → Image
print("\n▶ Running Text → Image retrieval (fine-tuned) ...")
ft_t2i_metrics = compute_retrieval_metrics(
    query_embs   = ft_txt_embs_t,
    gallery_embs = ft_img_embs_t,
    query_to_gt  = t2i_query_to_gt,
    direction    = "text-to-image",
    batch_size   = 512,
    device       = EVAL_DEVICE
)
print(f"\n   T→I: R@1={ft_t2i_metrics['R@1']}%  R@5={ft_t2i_metrics['R@5']}%  "
      f"R@10={ft_t2i_metrics['R@10']}%  "
      f"MedianRank={ft_t2i_metrics['MedianRank']}  "
      f"MeanRank={ft_t2i_metrics['MeanRank']}")

# ── 2. Build Comparison Table ─────────────────────────────────────────────────
comparison_rows = [
    {
        "Model"      : "xlm-roberta-base-ViT-B-32",
        "Setting"    : "Zero-Shot",
        "Direction"  : "Image → Text",
        "R@1"        : i2t_metrics["R@1"],
        "R@5"        : i2t_metrics["R@5"],
        "R@10"       : i2t_metrics["R@10"],
        "MedianRank" : i2t_metrics["MedianRank"],
        "MeanRank"   : i2t_metrics["MeanRank"],
    },
    {
        "Model"      : "xlm-roberta-base-ViT-B-32",
        "Setting"    : "Fine-Tuned",
        "Direction"  : "Image → Text",
        "R@1"        : ft_i2t_metrics["R@1"],
        "R@5"        : ft_i2t_metrics["R@5"],
        "R@10"       : ft_i2t_metrics["R@10"],
        "MedianRank" : ft_i2t_metrics["MedianRank"],
        "MeanRank"   : ft_i2t_metrics["MeanRank"],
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
    },
    {
        "Model"      : "xlm-roberta-base-ViT-B-32",
        "Setting"    : "Fine-Tuned",
        "Direction"  : "Text → Image",
        "R@1"        : ft_t2i_metrics["R@1"],
        "R@5"        : ft_t2i_metrics["R@5"],
        "R@10"       : ft_t2i_metrics["R@10"],
        "MedianRank" : ft_t2i_metrics["MedianRank"],
        "MeanRank"   : ft_t2i_metrics["MeanRank"],
    },
]

comparison_df   = pd.DataFrame(comparison_rows)
comparison_path = os.path.join(DIR_TABLES, "17_zeroshot_vs_finetuned.csv")
comparison_df.to_csv(comparison_path, index=False)

# ── 3. Print Clean Comparison Table ───────────────────────────────────────────
print(f"\n── Zero-Shot vs Fine-Tuned Comparison ────────────────────────────────")
print(f"{'Setting':<12} {'Direction':<16} {'R@1':>6} {'R@5':>6} "
      f"{'R@10':>6} {'MedRank':>9} {'MeanRank':>9}")
print("─" * 68)
for _, row in comparison_df.iterrows():
    print(f"{row['Setting']:<12} {row['Direction']:<16} "
          f"{row['R@1']:>6.2f} {row['R@5']:>6.2f} {row['R@10']:>6.2f} "
          f"{row['MedianRank']:>9} {row['MeanRank']:>9.1f}")

# ── 4. Compute Improvement ────────────────────────────────────────────────────
print(f"\n── Improvement (Fine-Tuned vs Zero-Shot) ─────────────────────────────")
for direction, zs, ft in [
    ("Image → Text", i2t_metrics,   ft_i2t_metrics),
    ("Text → Image", t2i_metrics,   ft_t2i_metrics),
]:
    r1_gain  = ft["R@1"]  - zs["R@1"]
    r5_gain  = ft["R@5"]  - zs["R@5"]
    r10_gain = ft["R@10"] - zs["R@10"]
    mr_gain  = zs["MedianRank"] - ft["MedianRank"]
    print(f"\n   {direction}:")
    print(f"      R@1  : {zs['R@1']:>6.2f}% → {ft['R@1']:>6.2f}%  "
          f"(+{r1_gain:.2f}%)")
    print(f"      R@5  : {zs['R@5']:>6.2f}% → {ft['R@5']:>6.2f}%  "
          f"(+{r5_gain:.2f}%)")
    print(f"      R@10 : {zs['R@10']:>6.2f}% → {ft['R@10']:>6.2f}%  "
          f"(+{r10_gain:.2f}%)")
    print(f"      MedianRank: {zs['MedianRank']} → {ft['MedianRank']}  "
          f"(↓{mr_gain} ranks)")

# ── 5. Update All-Results Tracker ─────────────────────────────────────────────
all_results = pd.read_csv(os.path.join(DIR_TABLES, "00_all_results_tracker.csv"))
ft_results  = comparison_df[comparison_df["Setting"] == "Fine-Tuned"].copy()
all_results = pd.concat([all_results, ft_results], ignore_index=True)
all_results.to_csv(
    os.path.join(DIR_TABLES, "00_all_results_tracker.csv"), index=False
)
print(f"\n✅ Comparison table saved → {comparison_path}")
print(f"✅ All-results tracker updated.")

# %% Notebook cell 43
# ── Cell 10.3: Visualize Zero-Shot vs Fine-Tuned Comparison ───────────────────

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle("Zero-Shot vs Fine-Tuned Retrieval — xlm-roberta-base-ViT-B-32",
             fontsize=14, fontweight="bold", y=1.02)

metrics_labels = ["R@1", "R@5", "R@10"]
x     = np.arange(len(metrics_labels))
width = 0.35

# ── 1. Image → Text ───────────────────────────────────────────────────────────
zs_i2t = [i2t_metrics["R@1"],    i2t_metrics["R@5"],    i2t_metrics["R@10"]]
ft_i2t = [ft_i2t_metrics["R@1"], ft_i2t_metrics["R@5"], ft_i2t_metrics["R@10"]]

bars1 = axes[0].bar(x - width/2, zs_i2t, width,
                    color="#90CAF9", edgecolor="#1565C0",
                    linewidth=1.2, label="Zero-Shot")
bars2 = axes[0].bar(x + width/2, ft_i2t, width,
                    color="#1565C0", edgecolor="#0D47A1",
                    linewidth=1.2, label="Fine-Tuned")

axes[0].set_title("Image → Text Retrieval", fontsize=12, fontweight="bold")
axes[0].set_xticks(x)
axes[0].set_xticklabels(metrics_labels, fontsize=12)
axes[0].set_ylabel("Recall (%)")
axes[0].set_ylim(0, max(ft_i2t) * 1.22)
axes[0].legend(fontsize=10)
axes[0].grid(axis="y", linestyle="--", alpha=0.4)
axes[0].set_axisbelow(True)

# Value labels + improvement arrows
for i, (zs, ft) in enumerate(zip(zs_i2t, ft_i2t)):
    axes[0].text(i - width/2, zs + 0.5, f"{zs:.1f}%",
                 ha="center", va="bottom", fontsize=9, color="#1565C0")
    axes[0].text(i + width/2, ft + 0.5, f"{ft:.1f}%",
                 ha="center", va="bottom", fontsize=9,
                 color="#0D47A1", fontweight="bold")
    gain = ft - zs
    axes[0].annotate(f"+{gain:.1f}%",
                     xy=(i + width/2, ft + 1.5),
                     ha="center", fontsize=8.5,
                     color="#2E7D32", fontweight="bold")

# Median rank annotation box
axes[0].text(0.97, 0.97,
             f"MedianRank\n"
             f"ZS: {i2t_metrics['MedianRank']} → FT: {ft_i2t_metrics['MedianRank']}\n"
             f"(↓{i2t_metrics['MedianRank']-ft_i2t_metrics['MedianRank']} ranks)",
             transform=axes[0].transAxes, ha="right", va="top", fontsize=9,
             bbox=dict(boxstyle="round,pad=0.4", facecolor="#E3F2FD",
                       edgecolor="#1565C0", alpha=0.9))

# ── 2. Text → Image ───────────────────────────────────────────────────────────
zs_t2i = [t2i_metrics["R@1"],    t2i_metrics["R@5"],    t2i_metrics["R@10"]]
ft_t2i = [ft_t2i_metrics["R@1"], ft_t2i_metrics["R@5"], ft_t2i_metrics["R@10"]]

bars3 = axes[1].bar(x - width/2, zs_t2i, width,
                    color="#A5D6A7", edgecolor="#2E7D32",
                    linewidth=1.2, label="Zero-Shot")
bars4 = axes[1].bar(x + width/2, ft_t2i, width,
                    color="#2E7D32", edgecolor="#1B5E20",
                    linewidth=1.2, label="Fine-Tuned")

axes[1].set_title("Text → Image Retrieval", fontsize=12, fontweight="bold")
axes[1].set_xticks(x)
axes[1].set_xticklabels(metrics_labels, fontsize=12)
axes[1].set_ylabel("Recall (%)")
axes[1].set_ylim(0, max(ft_t2i) * 1.22)
axes[1].legend(fontsize=10)
axes[1].grid(axis="y", linestyle="--", alpha=0.4)
axes[1].set_axisbelow(True)

for i, (zs, ft) in enumerate(zip(zs_t2i, ft_t2i)):
    axes[1].text(i - width/2, zs + 0.3, f"{zs:.1f}%",
                 ha="center", va="bottom", fontsize=9, color="#2E7D32")
    axes[1].text(i + width/2, ft + 0.3, f"{ft:.1f}%",
                 ha="center", va="bottom", fontsize=9,
                 color="#1B5E20", fontweight="bold")
    gain = ft - zs
    axes[1].annotate(f"+{gain:.1f}%",
                     xy=(i + width/2, ft + 1.2),
                     ha="center", fontsize=8.5,
                     color="#B71C1C", fontweight="bold")

axes[1].text(0.97, 0.97,
             f"MedianRank\n"
             f"ZS: {t2i_metrics['MedianRank']} → FT: {ft_t2i_metrics['MedianRank']}\n"
             f"(↓{t2i_metrics['MedianRank']-ft_t2i_metrics['MedianRank']} ranks)",
             transform=axes[1].transAxes, ha="right", va="top", fontsize=9,
             bbox=dict(boxstyle="round,pad=0.4", facecolor="#E8F5E9",
                       edgecolor="#2E7D32", alpha=0.9))

plt.tight_layout()
fig_path = os.path.join(DIR_FIGURES, "fig11_zeroshot_vs_finetuned.png")
plt.savefig(fig_path, dpi=150, bbox_inches="tight")
plt.savefig(os.path.join(DIR_PAPER, "fig11_zeroshot_vs_finetuned.pdf"),
            bbox_inches="tight")
plt.show()
print(f"✅ Figure saved → {fig_path}")

# ── Improvement Summary Table for Paper ───────────────────────────────────────
improvement_rows = []
for direction, zs, ft in [
    ("Image → Text", i2t_metrics, ft_i2t_metrics),
    ("Text → Image", t2i_metrics, ft_t2i_metrics),
]:
    improvement_rows.append({
        "Direction"         : direction,
        "ZS R@1"            : zs["R@1"],
        "FT R@1"            : ft["R@1"],
        "Gain R@1"          : round(ft["R@1"] - zs["R@1"], 2),
        "ZS R@5"            : zs["R@5"],
        "FT R@5"            : ft["R@5"],
        "Gain R@5"          : round(ft["R@5"] - zs["R@5"], 2),
        "ZS R@10"           : zs["R@10"],
        "FT R@10"           : ft["R@10"],
        "Gain R@10"         : round(ft["R@10"] - zs["R@10"], 2),
        "ZS MedianRank"     : zs["MedianRank"],
        "FT MedianRank"     : ft["MedianRank"],
        "MedianRank Drop"   : zs["MedianRank"] - ft["MedianRank"],
    })

improvement_df   = pd.DataFrame(improvement_rows)
improvement_path = os.path.join(DIR_TABLES, "18_improvement_summary.csv")
improvement_df.to_csv(improvement_path, index=False)
print(f"✅ Improvement summary saved → {improvement_path}")
print(f"\n── Improvement Summary Table ─────────────────────────────────────────")
print(improvement_df.to_string(index=False))

