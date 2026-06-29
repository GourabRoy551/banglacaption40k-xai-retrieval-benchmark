"""
Notebook section 11: Source-Wise Generalization Evaluation

Generated from banglacaption40k-xai-retrieval-benchmark.ipynb. Run from the repository root.
Notebook-only shell and magic commands are preserved as comments.
"""

# %% Notebook cell 45
# ── Cell 11.1: Per-Source Retrieval Evaluation ────────────────────────────────
# Evaluate fine-tuned model separately on Biboron, BNature, and Bornon
# test subsets to identify source-wise performance gaps.

print("── Per-Source Retrieval Evaluation (Fine-Tuned Model) ────────────────\n")

source_results = []
sources        = ["biboron", "bnature", "bornon"]

for src in tqdm(sources, desc="Evaluating per source"):
    # ── Get source-specific test images ───────────────────────────────────────
    src_test_imgs = test_unique_imgs[
        test_unique_imgs["source"] == src
    ].reset_index(drop=True)

    # ── Get source-specific test captions ─────────────────────────────────────
    src_test_caps = df_test[
        df_test["source"] == src
    ].reset_index(drop=True)

    print(f"\n   [{src.upper()}]")
    print(f"   Test images   : {len(src_test_imgs):,}")
    print(f"   Test captions : {len(src_test_caps):,}")

    # ── Get embeddings for this source ────────────────────────────────────────
    # Map source test images to their local indices in test_unique_imgs
    src_img_local_idxs = [
        test_img_local_idx[p] for p in src_test_imgs["image_path"]
    ]
    src_img_embs = ft_img_embs_t[src_img_local_idxs]

    # Map source test captions to their local indices in df_test
    src_cap_local_idxs = [
        i for i, row in enumerate(df_test.itertuples())
        if row.source == src
    ]
    src_txt_embs = ft_txt_embs_t[src_cap_local_idxs]

    # ── Build source-specific GT mappings ─────────────────────────────────────
    # Re-index within source subset
    src_img_path_to_local = {
        path: i for i, path in enumerate(src_test_imgs["image_path"].tolist())
    }

    src_i2t_gt = {}
    src_t2i_gt = {}
    for cap_local, (orig_cap_idx) in enumerate(src_cap_local_idxs):
        img_path      = df_test.iloc[orig_cap_idx]["image_path"]
        img_local_idx = src_img_path_to_local[img_path]

        if img_local_idx not in src_i2t_gt:
            src_i2t_gt[img_local_idx] = []
        src_i2t_gt[img_local_idx].append(cap_local)
        src_t2i_gt[cap_local] = [img_local_idx]

    # ── Run Retrieval ──────────────────────────────────────────────────────────
    i2t = compute_retrieval_metrics(
        query_embs   = src_img_embs,
        gallery_embs = src_txt_embs,
        query_to_gt  = src_i2t_gt,
        direction    = f"i2t-{src}",
        batch_size   = 256,
        device       = EVAL_DEVICE
    )
    t2i = compute_retrieval_metrics(
        query_embs   = src_txt_embs,
        gallery_embs = src_img_embs,
        query_to_gt  = src_t2i_gt,
        direction    = f"t2i-{src}",
        batch_size   = 512,
        device       = EVAL_DEVICE
    )

    print(f"   I→T: R@1={i2t['R@1']}%  R@5={i2t['R@5']}%  "
          f"R@10={i2t['R@10']}%  MedRank={i2t['MedianRank']}")
    print(f"   T→I: R@1={t2i['R@1']}%  R@5={t2i['R@5']}%  "
          f"R@10={t2i['R@10']}%  MedRank={t2i['MedianRank']}")

    source_results.append({
        "Source"         : src.capitalize(),
        "Test Images"    : len(src_test_imgs),
        "Test Captions"  : len(src_test_caps),
        "I2T R@1"        : i2t["R@1"],
        "I2T R@5"        : i2t["R@5"],
        "I2T R@10"       : i2t["R@10"],
        "I2T MedianRank" : i2t["MedianRank"],
        "I2T MeanRank"   : i2t["MeanRank"],
        "T2I R@1"        : t2i["R@1"],
        "T2I R@5"        : t2i["R@5"],
        "T2I R@10"       : t2i["R@10"],
        "T2I MedianRank" : t2i["MedianRank"],
        "T2I MeanRank"   : t2i["MeanRank"],
    })

# ── Save Source-Wise Results ───────────────────────────────────────────────────
source_results_df   = pd.DataFrame(source_results)
source_results_path = os.path.join(DIR_TABLES, "19_sourcewise_results.csv")
source_results_df.to_csv(source_results_path, index=False)

print(f"\n\n── Per-Source Results Summary ────────────────────────────────────────")
print(f"\n   Image → Text:")
print(f"   {'Source':<10} {'Images':>8} {'R@1':>7} {'R@5':>7} "
      f"{'R@10':>7} {'MedRank':>9}")
print("   " + "─" * 50)
for row in source_results:
    print(f"   {row['Source']:<10} {row['Test Images']:>8,} "
          f"{row['I2T R@1']:>7.2f} {row['I2T R@5']:>7.2f} "
          f"{row['I2T R@10']:>7.2f} {row['I2T MedianRank']:>9}")

print(f"\n   Text → Image:")
print(f"   {'Source':<10} {'Captions':>9} {'R@1':>7} {'R@5':>7} "
      f"{'R@10':>7} {'MedRank':>9}")
print("   " + "─" * 52)
for row in source_results:
    print(f"   {row['Source']:<10} {row['Test Captions']:>9,} "
          f"{row['T2I R@1']:>7.2f} {row['T2I R@5']:>7.2f} "
          f"{row['T2I R@10']:>7.2f} {row['T2I MedianRank']:>9}")

print(f"\n✅ Source-wise results saved → {source_results_path}")

# %% Notebook cell 46
# ── Cell 11.2: Visualize Source-Wise Results ──────────────────────────────────

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle("Per-Source Retrieval Performance — Fine-Tuned Model",
             fontsize=14, fontweight="bold", y=1.02)

metrics   = ["R@1", "R@5", "R@10"]
src_names = ["Biboron", "Bnature", "Bornon"]
x         = np.arange(len(metrics))
width     = 0.25
offsets   = [-width, 0, width]

# ── 1. Image → Text ───────────────────────────────────────────────────────────
for i, (src, row) in enumerate(zip(
    src_names,
    source_results
)):
    vals = [row["I2T R@1"], row["I2T R@5"], row["I2T R@10"]]
    src_key = src.lower()
    bars = axes[0].bar(
        x + offsets[i], vals, width,
        color=SOURCE_COLORS[src_key],
        edgecolor="white", linewidth=0.5,
        label=f"{src} (MedRank={row['I2T MedianRank']})"
    )
    for bar, val in zip(bars, vals):
        axes[0].text(
            bar.get_x() + bar.get_width()/2,
            bar.get_height() + 0.4,
            f"{val:.1f}",
            ha="center", va="bottom", fontsize=8, fontweight="bold"
        )

axes[0].set_title("Image → Text Retrieval by Source",
                  fontsize=12, fontweight="bold")
axes[0].set_xticks(x)
axes[0].set_xticklabels(metrics, fontsize=12)
axes[0].set_ylabel("Recall (%)")
axes[0].set_ylim(0, max(
    r["I2T R@10"] for r in source_results
) * 1.2)
axes[0].legend(fontsize=9, loc="upper left")
axes[0].grid(axis="y", linestyle="--", alpha=0.4)
axes[0].set_axisbelow(True)

# ── 2. Text → Image ───────────────────────────────────────────────────────────
for i, (src, row) in enumerate(zip(src_names, source_results)):
    vals    = [row["T2I R@1"], row["T2I R@5"], row["T2I R@10"]]
    src_key = src.lower()
    bars    = axes[1].bar(
        x + offsets[i], vals, width,
        color=SOURCE_COLORS[src_key],
        edgecolor="white", linewidth=0.5,
        label=f"{src} (MedRank={row['T2I MedianRank']})"
    )
    for bar, val in zip(bars, vals):
        axes[1].text(
            bar.get_x() + bar.get_width()/2,
            bar.get_height() + 0.3,
            f"{val:.1f}",
            ha="center", va="bottom", fontsize=8, fontweight="bold"
        )

axes[1].set_title("Text → Image Retrieval by Source",
                  fontsize=12, fontweight="bold")
axes[1].set_xticks(x)
axes[1].set_xticklabels(metrics, fontsize=12)
axes[1].set_ylabel("Recall (%)")
axes[1].set_ylim(0, max(
    r["T2I R@10"] for r in source_results
) * 1.2)
axes[1].legend(fontsize=9, loc="upper left")
axes[1].grid(axis="y", linestyle="--", alpha=0.4)
axes[1].set_axisbelow(True)

plt.tight_layout()
fig_path = os.path.join(DIR_FIGURES, "fig12_sourcewise_retrieval.png")
plt.savefig(fig_path, dpi=150, bbox_inches="tight")
plt.savefig(os.path.join(DIR_PAPER, "fig12_sourcewise_retrieval.pdf"),
            bbox_inches="tight")
plt.show()
print(f"✅ Figure saved → {fig_path}")

# ── Radar Chart: Source Comparison ────────────────────────────────────────────
from matplotlib.patches import FancyArrowPatch
import matplotlib.patches as mpatches

fig2, axes2 = plt.subplots(1, 2, figsize=(13, 5),
                            subplot_kw=dict(polar=True))
fig2.suptitle("Source-Wise Performance Radar — Fine-Tuned Model",
              fontsize=13, fontweight="bold", y=1.02)

radar_metrics  = ["I2T R@1", "I2T R@5", "I2T R@10",
                  "T2I R@1", "T2I R@5", "T2I R@10"]
radar_labels   = ["I→T\nR@1", "I→T\nR@5", "I→T\nR@10",
                  "T→I\nR@1", "T→I\nR@5", "T→I\nR@10"]
N              = len(radar_metrics)
angles         = [n / float(N) * 2 * np.pi for n in range(N)]
angles        += angles[:1]

for ax_idx, direction_metrics in enumerate([
    ["I2T R@1", "I2T R@5", "I2T R@10"],
    ["T2I R@1", "T2I R@5", "T2I R@10"],
]):
    ax     = axes2[ax_idx]
    n_met  = len(direction_metrics)
    ang    = [n / float(n_met) * 2 * np.pi for n in range(n_met)]
    ang   += ang[:1]
    labels = direction_metrics

    ax.set_xticks(ang[:-1])
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0, 60)
    ax.set_yticks([10, 20, 30, 40, 50])
    ax.set_yticklabels(["10", "20", "30", "40", "50"], fontsize=7)
    ax.grid(color="grey", linestyle="--", alpha=0.3)

    for row in source_results:
        src_key = row["Source"].lower()
        vals    = [row[m] for m in direction_metrics]
        vals   += vals[:1]
        ax.plot(ang, vals, color=SOURCE_COLORS[src_key],
                linewidth=2, linestyle="solid")
        ax.fill(ang, vals, color=SOURCE_COLORS[src_key], alpha=0.15)

    direction = "Image → Text" if ax_idx == 0 else "Text → Image"
    ax.set_title(direction, fontsize=11, fontweight="bold", pad=15)

# Legend
patches = [
    mpatches.Patch(color=SOURCE_COLORS[s.lower()], label=s)
    for s in src_names
]
fig2.legend(handles=patches, loc="lower center",
            ncol=3, fontsize=10, bbox_to_anchor=(0.5, -0.05))

plt.tight_layout()
fig2_path = os.path.join(DIR_FIGURES, "fig13_sourcewise_radar.png")
plt.savefig(fig2_path, dpi=150, bbox_inches="tight")
plt.savefig(os.path.join(DIR_PAPER, "fig13_sourcewise_radar.pdf"),
            bbox_inches="tight")
plt.show()
print(f"✅ Figure saved → {fig2_path}")

