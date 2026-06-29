"""
Notebook section 5: Dataset Profiling & Visualization

Generated from banglacaption40k-xai-retrieval-benchmark.ipynb. Run from the repository root.
Notebook-only shell and magic commands are preserved as comments.
"""

# %% Notebook cell 17
# ── Cell 5.1: Source Distribution Bar Chart ───────────────────────────────────
# Visualize the contribution of each source in the full dataset and per split.
# This becomes Figure 1 in the paper.

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

plt.rcParams.update({
    "font.family"  : "DejaVu Sans",
    "font.size"    : 12,
    "axes.titlesize": 14,
    "axes.labelsize": 13,
    "figure.dpi"   : 150,
})

SOURCE_COLORS = {
    "biboron": "#2196F3",   # blue
    "bnature": "#4CAF50",   # green
    "bornon" : "#FF9800",   # orange
}

# ── 1. Overall Source Distribution (unique images) ────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("BanglaCaption40K — Source Distribution", fontsize=15, fontweight="bold", y=1.02)

# Left: Caption row counts per source
source_caption_counts = df_clean["source"].value_counts()
bars1 = axes[0].bar(
    source_caption_counts.index,
    source_caption_counts.values,
    color=[SOURCE_COLORS[s] for s in source_caption_counts.index],
    edgecolor="black", linewidth=0.7, width=0.5
)
axes[0].set_title("Total Captions per Source")
axes[0].set_xlabel("Source")
axes[0].set_ylabel("Number of Captions")
axes[0].set_ylim(0, source_caption_counts.max() * 1.15)
for bar, val in zip(bars1, source_caption_counts.values):
    axes[0].text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 1500,
        f"{val:,}", ha="center", va="bottom", fontsize=11, fontweight="bold"
    )
axes[0].grid(axis="y", linestyle="--", alpha=0.5)
axes[0].set_axisbelow(True)

# Right: Unique image counts per source
source_image_counts = (
    df_clean.drop_duplicates("image_path")["source"].value_counts()
)
bars2 = axes[1].bar(
    source_image_counts.index,
    source_image_counts.values,
    color=[SOURCE_COLORS[s] for s in source_image_counts.index],
    edgecolor="black", linewidth=0.7, width=0.5
)
axes[1].set_title("Unique Images per Source")
axes[1].set_xlabel("Source")
axes[1].set_ylabel("Number of Unique Images")
axes[1].set_ylim(0, source_image_counts.max() * 1.15)
for bar, val in zip(bars2, source_image_counts.values):
    axes[1].text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 200,
        f"{val:,}", ha="center", va="bottom", fontsize=11, fontweight="bold"
    )
axes[1].grid(axis="y", linestyle="--", alpha=0.5)
axes[1].set_axisbelow(True)

plt.tight_layout()
fig_path = os.path.join(DIR_FIGURES, "fig01_source_distribution.png")
plt.savefig(fig_path, dpi=150, bbox_inches="tight")
plt.savefig(os.path.join(DIR_PAPER, "fig01_source_distribution.pdf"),
            bbox_inches="tight")
plt.show()
print(f"✅ Figure saved → {fig_path}")

# ── 2. Source Distribution Across Splits (Stacked Bar) ────────────────────────
fig2, ax2 = plt.subplots(figsize=(10, 5))
fig2.suptitle("Source Distribution Across Train / Val / Test Splits",
              fontsize=14, fontweight="bold")

splits      = ["Train", "Val", "Test"]
split_dfs   = [df_train, df_val, df_test]
sources     = ["biboron", "bnature", "bornon"]

split_source_counts = {}
for sname, sdf in zip(splits, split_dfs):
    unique_sdf = sdf.drop_duplicates("image_path")
    split_source_counts[sname] = {
        src: (unique_sdf["source"] == src).sum() for src in sources
    }

x      = np.arange(len(splits))
width  = 0.5
bottom = np.zeros(len(splits))

for src in sources:
    vals = [split_source_counts[s][src] for s in splits]
    bars = ax2.bar(x, vals, width, bottom=bottom,
                   label=src.capitalize(),
                   color=SOURCE_COLORS[src],
                   edgecolor="black", linewidth=0.6)
    # Add count labels inside bars
    for bar, val, bot in zip(bars, vals, bottom):
        if val > 200:
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                bot + val / 2,
                f"{val:,}", ha="center", va="center",
                fontsize=10, color="white", fontweight="bold"
            )
    bottom += np.array(vals)

ax2.set_xticks(x)
ax2.set_xticklabels(splits, fontsize=12)
ax2.set_xlabel("Split")
ax2.set_ylabel("Number of Unique Images")
ax2.legend(title="Source", loc="upper right")
ax2.grid(axis="y", linestyle="--", alpha=0.5)
ax2.set_axisbelow(True)

plt.tight_layout()
fig2_path = os.path.join(DIR_FIGURES, "fig02_split_source_distribution.png")
plt.savefig(fig2_path, dpi=150, bbox_inches="tight")
plt.savefig(os.path.join(DIR_PAPER, "fig02_split_source_distribution.pdf"),
            bbox_inches="tight")
plt.show()
print(f"✅ Figure saved → {fig2_path}")

# %% Notebook cell 18
# ── Cell 5.2: Caption Length Histograms ───────────────────────────────────────
# Visualize word count and character count distributions overall and per source.
# This becomes Figure 3 in the paper.

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("BanglaCaption40K — Caption Length Distribution",
             fontsize=15, fontweight="bold", y=1.01)

# ── 1. Word Count — Overall ───────────────────────────────────────────────────
axes[0, 0].hist(
    df_clean["word_count_norm"],
    bins=48, color="#2196F3", edgecolor="white", linewidth=0.4, alpha=0.9
)
axes[0, 0].axvline(df_clean["word_count_norm"].mean(),
                   color="red", linestyle="--", linewidth=1.5,
                   label=f'Mean = {df_clean["word_count_norm"].mean():.1f}')
axes[0, 0].axvline(df_clean["word_count_norm"].median(),
                   color="orange", linestyle="--", linewidth=1.5,
                   label=f'Median = {df_clean["word_count_norm"].median():.1f}')
axes[0, 0].set_title("Word Count — All Sources")
axes[0, 0].set_xlabel("Word Count")
axes[0, 0].set_ylabel("Number of Captions")
axes[0, 0].legend(fontsize=10)
axes[0, 0].grid(axis="y", linestyle="--", alpha=0.5)
axes[0, 0].set_axisbelow(True)

# ── 2. Character Count — Overall ─────────────────────────────────────────────
axes[0, 1].hist(
    df_clean["char_count_norm"],
    bins=60, color="#4CAF50", edgecolor="white", linewidth=0.4, alpha=0.9
)
axes[0, 1].axvline(df_clean["char_count_norm"].mean(),
                   color="red", linestyle="--", linewidth=1.5,
                   label=f'Mean = {df_clean["char_count_norm"].mean():.1f}')
axes[0, 1].axvline(df_clean["char_count_norm"].median(),
                   color="orange", linestyle="--", linewidth=1.5,
                   label=f'Median = {df_clean["char_count_norm"].median():.1f}')
axes[0, 1].set_title("Character Count — All Sources")
axes[0, 1].set_xlabel("Character Count")
axes[0, 1].set_ylabel("Number of Captions")
axes[0, 1].legend(fontsize=10)
axes[0, 1].grid(axis="y", linestyle="--", alpha=0.5)
axes[0, 1].set_axisbelow(True)

# ── 3. Word Count — Per Source (overlapping KDE-style histogram) ──────────────
for src, color in SOURCE_COLORS.items():
    subset = df_clean[df_clean["source"] == src]["word_count_norm"]
    axes[1, 0].hist(
        subset, bins=48, alpha=0.5, color=color,
        edgecolor="white", linewidth=0.3,
        label=f"{src.capitalize()} (n={len(subset):,})"
    )
axes[1, 0].set_title("Word Count — Per Source")
axes[1, 0].set_xlabel("Word Count")
axes[1, 0].set_ylabel("Number of Captions")
axes[1, 0].legend(fontsize=10)
axes[1, 0].grid(axis="y", linestyle="--", alpha=0.5)
axes[1, 0].set_axisbelow(True)

# ── 4. Character Count — Per Source ──────────────────────────────────────────
for src, color in SOURCE_COLORS.items():
    subset = df_clean[df_clean["source"] == src]["char_count_norm"]
    axes[1, 1].hist(
        subset, bins=60, alpha=0.5, color=color,
        edgecolor="white", linewidth=0.3,
        label=f"{src.capitalize()} (n={len(subset):,})"
    )
axes[1, 1].set_title("Character Count — Per Source")
axes[1, 1].set_xlabel("Character Count")
axes[1, 1].set_ylabel("Number of Captions")
axes[1, 1].legend(fontsize=10)
axes[1, 1].grid(axis="y", linestyle="--", alpha=0.5)
axes[1, 1].set_axisbelow(True)

plt.tight_layout()
fig_path = os.path.join(DIR_FIGURES, "fig03_caption_length_histograms.png")
plt.savefig(fig_path, dpi=150, bbox_inches="tight")
plt.savefig(os.path.join(DIR_PAPER, "fig03_caption_length_histograms.pdf"),
            bbox_inches="tight")
plt.show()
print(f"✅ Figure saved → {fig_path}")

# ── 5. Save Per-Source Caption Statistics Table for Paper ─────────────────────
per_source_stats = []
for src in tqdm(["biboron", "bnature", "bornon"], desc="Computing per-source stats"):
    subset = df_clean[df_clean["source"] == src]
    per_source_stats.append({
        "Source"           : src.capitalize(),
        "Captions"         : len(subset),
        "Unique Images"    : subset["image_path"].nunique(),
        "Avg Words"        : round(subset["word_count_norm"].mean(), 2),
        "Median Words"     : round(subset["word_count_norm"].median(), 2),
        "Std Words"        : round(subset["word_count_norm"].std(), 2),
        "Avg Chars"        : round(subset["char_count_norm"].mean(), 2),
        "Median Chars"     : round(subset["char_count_norm"].median(), 2),
        "Min Words"        : int(subset["word_count_norm"].min()),
        "Max Words"        : int(subset["word_count_norm"].max()),
        "Avg Caps/Image"   : round(len(subset) / subset["image_path"].nunique(), 2),
    })

per_source_df = pd.DataFrame(per_source_stats)
per_source_path = os.path.join(DIR_TABLES, "10_per_source_caption_stats.csv")
per_source_df.to_csv(per_source_path, index=False)
print(f"✅ Per-source stats saved → {per_source_path}")
print(f"\n── Per-Source Caption Statistics ────────────────────────────────────")
print(per_source_df.to_string(index=False))

# %% Notebook cell 19
# ── Cell 5.3: Captions Per Image Distribution ─────────────────────────────────
# Shows how many captions each unique image has, overall and per source.
# Important for understanding the retrieval pool complexity.

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("BanglaCaption40K — Captions Per Image Distribution",
             fontsize=15, fontweight="bold", y=1.02)

# ── 1. Overall Captions Per image_path ────────────────────────────────────────
caps_per_img = df_clean.groupby("image_path").size().reset_index(name="caption_count")
cap_counts   = caps_per_img["caption_count"].value_counts().sort_index()

bars = axes[0].bar(
    cap_counts.index, cap_counts.values,
    color="#7B1FA2", edgecolor="white", linewidth=0.5, alpha=0.85
)
axes[0].set_title("Captions Per Image — All Sources")
axes[0].set_xlabel("Number of Captions per Image")
axes[0].set_ylabel("Number of Images")
axes[0].set_xticks(cap_counts.index)
for bar, val in zip(bars, cap_counts.values):
    axes[0].text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 50,
        f"{val:,}", ha="center", va="bottom", fontsize=8.5, fontweight="bold"
    )
axes[0].grid(axis="y", linestyle="--", alpha=0.5)
axes[0].set_axisbelow(True)

# Add mean line
mean_caps = caps_per_img["caption_count"].mean()
axes[0].axvline(mean_caps, color="red", linestyle="--", linewidth=1.5,
                label=f"Mean = {mean_caps:.2f}")
axes[0].legend(fontsize=10)

# ── 2. Captions Per Image — Per Source (Box Plot) ─────────────────────────────
caps_per_img_source = (
    df_clean.groupby(["image_path", "source"])
    .size()
    .reset_index(name="caption_count")
)

source_order  = ["biboron", "bnature", "bornon"]
source_labels = ["Biboron", "BNature", "Bornon"]
data_by_source = [
    caps_per_img_source[caps_per_img_source["source"] == src]["caption_count"].values
    for src in source_order
]

bp = axes[1].boxplot(
    data_by_source,
    labels=source_labels,
    patch_artist=True,
    medianprops=dict(color="black", linewidth=2),
    whiskerprops=dict(linewidth=1.5),
    capprops=dict(linewidth=1.5),
    flierprops=dict(marker="o", markersize=3, alpha=0.4)
)
for patch, src in zip(bp["boxes"], source_order):
    patch.set_facecolor(SOURCE_COLORS[src])
    patch.set_alpha(0.8)

axes[1].set_title("Captions Per Image — Per Source (Box Plot)")
axes[1].set_xlabel("Source")
axes[1].set_ylabel("Number of Captions per Image")
axes[1].grid(axis="y", linestyle="--", alpha=0.5)
axes[1].set_axisbelow(True)

# Add mean markers
for i, data in enumerate(data_by_source, start=1):
    axes[1].plot(i, np.mean(data), marker="D", color="red",
                 markersize=7, zorder=5, label="Mean" if i == 1 else "")
axes[1].legend(fontsize=10)

plt.tight_layout()
fig_path = os.path.join(DIR_FIGURES, "fig04_captions_per_image.png")
plt.savefig(fig_path, dpi=150, bbox_inches="tight")
plt.savefig(os.path.join(DIR_PAPER, "fig04_captions_per_image.pdf"),
            bbox_inches="tight")
plt.show()
print(f"✅ Figure saved → {fig_path}")

# ── 3. Save Captions-Per-Image Stats Table ────────────────────────────────────
caps_stats = []
for src in tqdm(source_order, desc="Computing caps-per-image stats"):
    data = caps_per_img_source[
        caps_per_img_source["source"] == src
    ]["caption_count"]
    caps_stats.append({
        "Source"       : src.capitalize(),
        "Unique Images": len(data),
        "Min Caps"     : int(data.min()),
        "Max Caps"     : int(data.max()),
        "Mean Caps"    : round(data.mean(), 2),
        "Median Caps"  : round(data.median(), 2),
        "Std Caps"     : round(data.std(), 2),
    })

caps_stats_df = pd.DataFrame(caps_stats)
caps_stats_path = os.path.join(DIR_TABLES, "11_captions_per_image_stats.csv")
caps_stats_df.to_csv(caps_stats_path, index=False)
print(f"✅ Captions-per-image stats saved → {caps_stats_path}")
print(f"\n── Captions Per Image Statistics ────────────────────────────────────")
print(caps_stats_df.to_string(index=False))

# %% Notebook cell 20
# ── Cell 5.4: Sample Image-Caption Pairs Display ──────────────────────────────
# Display representative image-caption pairs from each source.
# This becomes a qualitative figure in the paper's dataset section.
# Shows visual and linguistic diversity across Biboron, BNature, and Bornon.

from PIL import Image as PILImage
import textwrap

def show_sample_pairs(source, n_images=3, n_captions=2, ax_start=0, axes_row=None):
    """Display n_images from a source with n_captions each."""
    source_df   = df_clean[df_clean["source"] == source]
    sample_imgs = (
        source_df.drop_duplicates("image_path")
        .sample(n=n_images, random_state=SEED)["image_path"]
        .tolist()
    )
    return sample_imgs

# ── 1. Pick 3 images × 3 sources = 9 panels ───────────────────────────────────
N_IMAGES = 3
sources  = ["biboron", "bnature", "bornon"]

fig, axes = plt.subplots(
    3, N_IMAGES, figsize=(15, 13),
    gridspec_kw={"hspace": 0.6, "wspace": 0.3}
)
fig.suptitle("BanglaCaption40K — Sample Image-Caption Pairs by Source",
             fontsize=14, fontweight="bold", y=1.01)

for row_idx, src in enumerate(tqdm(sources, desc="Rendering source rows")):
    src_df      = df_clean[df_clean["source"] == src]
    sample_imgs = (
        src_df.drop_duplicates("image_path")
        .sample(n=N_IMAGES, random_state=SEED)["image_path"]
        .tolist()
    )

    for col_idx, img_path in enumerate(sample_imgs):
        ax = axes[row_idx, col_idx]

        # Load and display image
        full_img_path = os.path.join(DATASET_ROOT, img_path)
        try:
            img = PILImage.open(full_img_path).convert("RGB")
            ax.imshow(img)
        except Exception as e:
            ax.text(0.5, 0.5, "Image\nNot Found",
                    ha="center", va="center", transform=ax.transAxes)

        # Get up to 2 captions for this image
        captions = src_df[src_df["image_path"] == img_path][
            "caption_normalized"
        ].values[:2]

        # Build caption text
        caption_text = ""
        for i, cap in enumerate(captions):
            wrapped = textwrap.fill(cap, width=42)
            caption_text += f"[{i+1}] {wrapped}\n"

        # Style the axes
        ax.set_title(
            f"[{src.upper()}]\n{caption_text.strip()}",
            fontsize=7.5,
            loc="center",
            pad=6,
            wrap=True,
            color="#1a1a1a"
        )
        ax.axis("off")

        # Add colored border per source
        for spine in ax.spines.values():
            spine.set_edgecolor(SOURCE_COLORS[src])
            spine.set_linewidth(3)
            spine.set_visible(True)

plt.tight_layout()
fig_path = os.path.join(DIR_FIGURES, "fig05_sample_image_caption_pairs.png")
plt.savefig(fig_path, dpi=150, bbox_inches="tight")
plt.savefig(os.path.join(DIR_PAPER, "fig05_sample_image_caption_pairs.pdf"),
            bbox_inches="tight")
plt.show()
print(f"✅ Figure saved → {fig_path}")

# ── 2. Print Sample Captions to Console for Verification ──────────────────────
print("\n── Sample Captions Per Source (Console) ─────────────────────────────")
for src in sources:
    print(f"\n  [{src.upper()}]")
    src_df    = df_clean[df_clean["source"] == src]
    sample    = src_df.sample(n=3, random_state=SEED)[
        ["image_path", "caption_normalized", "word_count_norm"]
    ]
    for _, row in sample.iterrows():
        print(f"    image  : {row['image_path']}")
        print(f"    caption: {row['caption_normalized']}")
        print(f"    words  : {row['word_count_norm']}")
        print()

# %% Notebook cell 21
# ── Cell 5.5: Dataset Summary Statistics Table (Paper-Ready) ──────────────────
# Produces the master dataset statistics table for the paper.
# Combines all profiling results into one clean summary figure + CSV.

fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle("BanglaCaption40K — Dataset Summary Statistics",
             fontsize=14, fontweight="bold", y=1.02)

# ── 1. Pie Chart: Caption Share by Source ─────────────────────────────────────
source_caps = df_clean["source"].value_counts()
wedge_colors = [SOURCE_COLORS[s] for s in source_caps.index]
wedges, texts, autotexts = axes[0].pie(
    source_caps.values,
    labels=[s.capitalize() for s in source_caps.index],
    autopct="%1.1f%%",
    colors=wedge_colors,
    startangle=140,
    wedgeprops=dict(edgecolor="white", linewidth=1.5),
    textprops=dict(fontsize=11)
)
for at in autotexts:
    at.set_fontsize(10)
    at.set_fontweight("bold")
axes[0].set_title("Caption Share by Source", fontsize=12, fontweight="bold")

# ── 2. Pie Chart: Image Share by Source ───────────────────────────────────────
source_imgs = df_clean.drop_duplicates("image_path")["source"].value_counts()
wedge_colors2 = [SOURCE_COLORS[s] for s in source_imgs.index]
wedges2, texts2, autotexts2 = axes[1].pie(
    source_imgs.values,
    labels=[s.capitalize() for s in source_imgs.index],
    autopct="%1.1f%%",
    colors=wedge_colors2,
    startangle=140,
    wedgeprops=dict(edgecolor="white", linewidth=1.5),
    textprops=dict(fontsize=11)
)
for at in autotexts2:
    at.set_fontsize(10)
    at.set_fontweight("bold")
axes[1].set_title("Image Share by Source", fontsize=12, fontweight="bold")

# ── 3. Summary Table as Matplotlib Table ──────────────────────────────────────
axes[2].axis("off")

table_data = [
    ["Metric", "Biboron", "BNature", "Bornon", "Total"],
    ["Captions",
     f"{(df_clean['source']=='biboron').sum():,}",
     f"{(df_clean['source']=='bnature').sum():,}",
     f"{(df_clean['source']=='bornon').sum():,}",
     f"{len(df_clean):,}"],
    ["Unique Images",
     f"{df_clean[df_clean['source']=='biboron']['image_path'].nunique():,}",
     f"{df_clean[df_clean['source']=='bnature']['image_path'].nunique():,}",
     f"{df_clean[df_clean['source']=='bornon']['image_path'].nunique():,}",
     f"{df_clean['image_path'].nunique():,}"],
    ["Avg Words/Cap",
     f"{df_clean[df_clean['source']=='biboron']['word_count_norm'].mean():.1f}",
     f"{df_clean[df_clean['source']=='bnature']['word_count_norm'].mean():.1f}",
     f"{df_clean[df_clean['source']=='bornon']['word_count_norm'].mean():.1f}",
     f"{df_clean['word_count_norm'].mean():.1f}"],
    ["Avg Chars/Cap",
     f"{df_clean[df_clean['source']=='biboron']['char_count_norm'].mean():.1f}",
     f"{df_clean[df_clean['source']=='bnature']['char_count_norm'].mean():.1f}",
     f"{df_clean[df_clean['source']=='bornon']['char_count_norm'].mean():.1f}",
     f"{df_clean['char_count_norm'].mean():.1f}"],
    ["Avg Caps/Image",
     f"{len(df_clean[df_clean['source']=='biboron'])/df_clean[df_clean['source']=='biboron']['image_path'].nunique():.2f}",
     f"{len(df_clean[df_clean['source']=='bnature'])/df_clean[df_clean['source']=='bnature']['image_path'].nunique():.2f}",
     f"{len(df_clean[df_clean['source']=='bornon'])/df_clean[df_clean['source']=='bornon']['image_path'].nunique():.2f}",
     f"{len(df_clean)/df_clean['image_path'].nunique():.2f}"],
    ["Train Images",
     f"{(df_train.drop_duplicates('image_path')['source']=='biboron').sum():,}",
     f"{(df_train.drop_duplicates('image_path')['source']=='bnature').sum():,}",
     f"{(df_train.drop_duplicates('image_path')['source']=='bornon').sum():,}",
     f"{df_train['image_path'].nunique():,}"],
    ["Test Images",
     f"{(df_test.drop_duplicates('image_path')['source']=='biboron').sum():,}",
     f"{(df_test.drop_duplicates('image_path')['source']=='bnature').sum():,}",
     f"{(df_test.drop_duplicates('image_path')['source']=='bornon').sum():,}",
     f"{df_test['image_path'].nunique():,}"],
]

tbl = axes[2].table(
    cellText=table_data[1:],
    colLabels=table_data[0],
    cellLoc="center",
    loc="center",
    bbox=[0, 0, 1, 1]
)
tbl.auto_set_font_size(False)
tbl.set_fontsize(9)

# Style header row
for j in range(5):
    tbl[0, j].set_facecolor("#263238")
    tbl[0, j].set_text_props(color="white", fontweight="bold")

# Alternate row colors
for i in range(1, len(table_data)):
    for j in range(5):
        if i % 2 == 0:
            tbl[i, j].set_facecolor("#F5F5F5")
        else:
            tbl[i, j].set_facecolor("#FFFFFF")
        # Color source columns
        if j == 1: tbl[i, j].set_facecolor("#E3F2FD")
        if j == 2: tbl[i, j].set_facecolor("#E8F5E9")
        if j == 3: tbl[i, j].set_facecolor("#FFF3E0")

axes[2].set_title("Dataset Statistics Summary", fontsize=12,
                  fontweight="bold", pad=10)

plt.tight_layout()
fig_path = os.path.join(DIR_FIGURES, "fig06_dataset_summary_table.png")
plt.savefig(fig_path, dpi=150, bbox_inches="tight")
plt.savefig(os.path.join(DIR_PAPER, "fig06_dataset_summary_table.pdf"),
            bbox_inches="tight")
plt.show()
print(f"✅ Figure saved → {fig_path}")

# ── 4. Save as Clean CSV for Paper ────────────────────────────────────────────
summary_rows = []
for src in tqdm(["biboron", "bnature", "bornon"], desc="Building summary table"):
    src_df = df_clean[df_clean["source"] == src]
    summary_rows.append({
        "Source"            : src.capitalize(),
        "Total Captions"    : len(src_df),
        "Unique Images"     : src_df["image_path"].nunique(),
        "Avg Words/Caption" : round(src_df["word_count_norm"].mean(), 2),
        "Median Words"      : round(src_df["word_count_norm"].median(), 2),
        "Avg Chars/Caption" : round(src_df["char_count_norm"].mean(), 2),
        "Avg Captions/Image": round(len(src_df)/src_df["image_path"].nunique(), 2),
        "Train Images"      : int((df_train.drop_duplicates("image_path")["source"]==src).sum()),
        "Val Images"        : int((df_val.drop_duplicates("image_path")["source"]==src).sum()),
        "Test Images"       : int((df_test.drop_duplicates("image_path")["source"]==src).sum()),
    })

# Add Total row
summary_rows.append({
    "Source"            : "TOTAL",
    "Total Captions"    : len(df_clean),
    "Unique Images"     : df_clean["image_path"].nunique(),
    "Avg Words/Caption" : round(df_clean["word_count_norm"].mean(), 2),
    "Median Words"      : round(df_clean["word_count_norm"].median(), 2),
    "Avg Chars/Caption" : round(df_clean["char_count_norm"].mean(), 2),
    "Avg Captions/Image": round(len(df_clean)/df_clean["image_path"].nunique(), 2),
    "Train Images"      : df_train["image_path"].nunique(),
    "Val Images"        : df_val["image_path"].nunique(),
    "Test Images"       : df_test["image_path"].nunique(),
})

master_stats_df   = pd.DataFrame(summary_rows)
master_stats_path = os.path.join(DIR_TABLES, "12_master_dataset_statistics.csv")
master_stats_df.to_csv(master_stats_path, index=False)
print(f"✅ Master dataset statistics saved → {master_stats_path}")
print(f"\n── Master Dataset Statistics Table ──────────────────────────────────")
print(master_stats_df.to_string(index=False))

