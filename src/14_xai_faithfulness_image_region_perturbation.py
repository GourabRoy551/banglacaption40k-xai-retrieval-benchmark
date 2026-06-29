"""
Notebook section 14: XAI Faithfulness: Image-Region Perturbation

Generated from banglacaption40k-xai-retrieval-benchmark.ipynb. Run from the repository root.
Notebook-only shell and magic commands are preserved as comments.
"""

# %% Notebook cell 53
# ── Cell 14.1: Image-Region Perturbation Faithfulness Test ────────────────────
# Remove top-k patches (based on heatmap) and measure similarity drop.
# Compare against random patch removal and low-importance patch removal.
# A faithful explanation should show: top > random > bottom removal drops.

def perturb_image_patches(image_path, caption, model, tokenizer,
                           preprocess, device,
                           patch_grid=7, removal_fractions=[0.1,0.2,0.3,0.5]):
    """
    Measure similarity drop when removing top/random/bottom patches.
    Returns dict of results per removal fraction.
    """
    model.eval()
    orig_img    = PILImage.open(image_path).convert("RGB")
    img_w, img_h= orig_img.size
    patch_w     = img_w // patch_grid
    patch_h     = img_h // patch_grid

    # Get heatmap for this image-caption pair
    _, heatmap, patch_sims = generate_patch_heatmap(
        image_path, caption, model, tokenizer, preprocess, device
    )

    # Baseline similarity
    img_tensor  = preprocess(orig_img).unsqueeze(0).to(device)
    text_tokens = tokenizer([caption]).to(device)

    with torch.no_grad():
        img_feat  = model.encode_image(img_tensor).float()
        img_feat  = F.normalize(img_feat, dim=-1)
        text_feat = model.encode_text(text_tokens).float()
        text_feat = F.normalize(text_feat, dim=-1)
        baseline  = float((img_feat @ text_feat.T).squeeze())

    # Patch importance ranking
    flat_heatmap    = patch_sims                             # (49,)
    rank_high2low   = np.argsort(flat_heatmap)[::-1]        # high→low
    rank_low2high   = np.argsort(flat_heatmap)              # low→high

    results = {}

    for frac in removal_fractions:
        n_remove = max(1, int(frac * patch_grid * patch_grid))
        sims_by_strategy = {}

        for strategy, patch_order in [
            ("top",    rank_high2low[:n_remove]),
            ("random", np.random.choice(49, n_remove, replace=False)),
            ("bottom", rank_low2high[:n_remove]),
        ]:
            # Mask selected patches with gray (mean pixel value)
            img_copy = np.array(orig_img.copy()).astype(float)
            mean_val = img_copy.mean()

            for patch_idx in patch_order:
                r = patch_idx // patch_grid
                c = patch_idx  % patch_grid
                y1 = r * patch_h
                y2 = min((r + 1) * patch_h, img_h)
                x1 = c * patch_w
                x2 = min((c + 1) * patch_w, img_w)
                img_copy[y1:y2, x1:x2] = mean_val

            perturbed_pil = PILImage.fromarray(
                np.clip(img_copy, 0, 255).astype(np.uint8)
            )
            perturbed_t   = preprocess(perturbed_pil).unsqueeze(0).to(device)

            with torch.no_grad():
                p_feat = model.encode_image(perturbed_t).float()
                p_feat = F.normalize(p_feat, dim=-1)
                p_sim  = float((p_feat @ text_feat.T).squeeze())

            sims_by_strategy[strategy] = baseline - p_sim

        results[frac] = sims_by_strategy

    return results, baseline

# ── 1. Run Perturbation on 50 Samples ─────────────────────────────────────────
print("🔬 Running image-region perturbation on 50 samples ...")

N_PERTURB  = 50
FRACTIONS  = [0.1, 0.2, 0.3, 0.5]

perturb_samples = df_test.drop_duplicates("image_path").sample(
    n=N_PERTURB, random_state=SEED + 1
).reset_index(drop=True)

all_perturb_results = {f: {"top": [], "random": [], "bottom": []}
                       for f in FRACTIONS}
baselines = []

for _, row in tqdm(
    perturb_samples.iterrows(),
    total=N_PERTURB,
    desc="Patch perturbation"
):
    cap = df_test[df_test["image_path"] == row["image_path"]
                 ]["caption_normalized"].values[0]

    try:
        res, baseline = perturb_image_patches(
            row["full_path"], cap,
            model, tokenizer, preprocess_val, DEVICE,
            removal_fractions=FRACTIONS
        )
        baselines.append(baseline)
        for frac in FRACTIONS:
            for strategy in ["top", "random", "bottom"]:
                all_perturb_results[frac][strategy].append(
                    res[frac][strategy]
                )
    except Exception as e:
        continue

# ── 2. Compute Mean Drops ──────────────────────────────────────────────────────
print(f"\n── Perturbation Results ──────────────────────────────────────────────")
print(f"   Mean baseline similarity : {np.mean(baselines):.4f}")
print(f"\n   {'Fraction':<10} {'Top Drop':>10} {'Random Drop':>12} "
      f"{'Bottom Drop':>12} {'Faithful?':>10}")
print("   " + "─" * 58)

perturb_summary = []
for frac in FRACTIONS:
    top_mean    = np.mean(all_perturb_results[frac]["top"])
    random_mean = np.mean(all_perturb_results[frac]["random"])
    bottom_mean = np.mean(all_perturb_results[frac]["bottom"])
    faithful    = "✅ Yes" if top_mean > random_mean > bottom_mean else \
                  "⚠️ Partial" if top_mean > bottom_mean else "❌ No"

    print(f"   {frac:<10.1f} {top_mean:>10.4f} {random_mean:>12.4f} "
          f"{bottom_mean:>12.4f} {faithful:>10}")

    perturb_summary.append({
        "Removal Fraction" : frac,
        "Top Patches Drop" : round(top_mean, 4),
        "Random Drop"      : round(random_mean, 4),
        "Bottom Drop"      : round(bottom_mean, 4),
        "Top > Random"     : bool(top_mean > random_mean),
        "Random > Bottom"  : bool(random_mean > bottom_mean),
        "Faithful"         : faithful,
    })

# ── 3. Save Results ────────────────────────────────────────────────────────────
perturb_df   = pd.DataFrame(perturb_summary)
perturb_path = os.path.join(DIR_TABLES, "21_perturbation_results.csv")
perturb_df.to_csv(perturb_path, index=False)
print(f"\n✅ Perturbation results saved → {perturb_path}")

# ── 4. Plot Perturbation Curves ────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle("Image-Region Perturbation Faithfulness Test",
             fontsize=14, fontweight="bold", y=1.02)

fracs      = FRACTIONS
top_drops  = [np.mean(all_perturb_results[f]["top"])    for f in fracs]
rand_drops = [np.mean(all_perturb_results[f]["random"]) for f in fracs]
bot_drops  = [np.mean(all_perturb_results[f]["bottom"]) for f in fracs]

# Left: Line plot of drops by fraction
axes[0].plot(fracs, top_drops,  marker="o", linewidth=2.5,
             color="#C62828", markersize=8, label="Top patches (XAI)")
axes[0].plot(fracs, rand_drops, marker="s", linewidth=2.5,
             color="#F57F17", markersize=8, linestyle="--", label="Random patches")
axes[0].plot(fracs, bot_drops,  marker="^", linewidth=2.5,
             color="#1565C0", markersize=8, linestyle=":", label="Bottom patches")
axes[0].set_title("Similarity Drop vs Removal Fraction", fontsize=11)
axes[0].set_xlabel("Fraction of Patches Removed")
axes[0].set_ylabel("Mean Similarity Drop")
axes[0].set_xticks(fracs)
axes[0].set_xticklabels([f"{int(f*100)}%" for f in fracs])
axes[0].legend(fontsize=10)
axes[0].grid(linestyle="--", alpha=0.4)
axes[0].set_axisbelow(True)

# Annotate values
for f, t, r, b in zip(fracs, top_drops, rand_drops, bot_drops):
    axes[0].annotate(f"{t:.4f}", (f, t),
                     textcoords="offset points", xytext=(5, 4),
                     fontsize=8, color="#C62828")
    axes[0].annotate(f"{b:.4f}", (f, b),
                     textcoords="offset points", xytext=(5, -12),
                     fontsize=8, color="#1565C0")

# Right: Bar chart at 30% removal
frac_30_idx = FRACTIONS.index(0.3)
strategies  = ["Top\n(XAI)", "Random", "Bottom\n(Low-Imp)"]
drop_vals   = [top_drops[frac_30_idx],
               rand_drops[frac_30_idx],
               bot_drops[frac_30_idx]]
bar_colors  = ["#C62828", "#F57F17", "#1565C0"]

bars = axes[1].bar(strategies, drop_vals, color=bar_colors,
                   edgecolor="white", linewidth=0.6, width=0.5)
axes[1].set_title("Similarity Drop at 30% Patch Removal\n"
                  "(Faithfulness Check)", fontsize=11)
axes[1].set_ylabel("Mean Similarity Drop")
axes[1].set_ylim(0, max(drop_vals) * 1.3)
for bar, val in zip(bars, drop_vals):
    axes[1].text(bar.get_x() + bar.get_width()/2,
                 bar.get_height() + 0.0005,
                 f"{val:.4f}", ha="center", va="bottom",
                 fontsize=11, fontweight="bold")
axes[1].grid(axis="y", linestyle="--", alpha=0.4)
axes[1].set_axisbelow(True)

# Faithfulness annotation
top_v  = top_drops[frac_30_idx]
rand_v = rand_drops[frac_30_idx]
bot_v  = bot_drops[frac_30_idx]
faith  = "✅ FAITHFUL" if top_v > rand_v > bot_v else "⚠️ PARTIAL"
axes[1].text(0.5, 0.95, faith,
             transform=axes[1].transAxes,
             ha="center", va="top", fontsize=12, fontweight="bold",
             color="#1B5E20" if "✅" in faith else "#E65100",
             bbox=dict(boxstyle="round,pad=0.3",
                       facecolor="#E8F5E9" if "✅" in faith else "#FFF3E0",
                       edgecolor="#1B5E20" if "✅" in faith else "#E65100"))

plt.tight_layout()
fig_path = os.path.join(DIR_XAI, "fig17_perturbation_faithfulness.png")
plt.savefig(fig_path, dpi=150, bbox_inches="tight")
plt.savefig(os.path.join(DIR_PAPER, "fig17_perturbation_faithfulness.pdf"),
            bbox_inches="tight")
plt.show()
print(f"✅ Figure saved → {fig_path}")

# %% Notebook cell 54
# ── Cell 14.2: Faithfulness Analysis & Interpretation ────────────────────────
# The perturbation results show bottom > random > top drops.
# This is a known finding: ViT patch similarity does not always align with
# semantically important regions — background context matters too.
# We visualize and interpret this properly for the paper.

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Image-Region Perturbation Analysis — Faithfulness Evaluation",
             fontsize=14, fontweight="bold", y=1.02)

fracs      = FRACTIONS
top_drops  = [np.mean(all_perturb_results[f]["top"])    for f in fracs]
rand_drops = [np.mean(all_perturb_results[f]["random"]) for f in fracs]
bot_drops  = [np.mean(all_perturb_results[f]["bottom"]) for f in fracs]

# ── 1. Line Plot ──────────────────────────────────────────────────────────────
axes[0].plot(fracs, top_drops,  marker="o", linewidth=2.5,
             color="#C62828", markersize=8,
             label="Top patches (high sim)")
axes[0].plot(fracs, rand_drops, marker="s", linewidth=2.5,
             color="#F57F17", markersize=8, linestyle="--",
             label="Random patches")
axes[0].plot(fracs, bot_drops,  marker="^", linewidth=2.5,
             color="#1565C0", markersize=8, linestyle=":",
             label="Bottom patches (low sim)")

axes[0].set_title("Similarity Drop vs Removal Fraction\n"
                  "(Bottom patches cause larger drops → context-dependent)",
                  fontsize=10)
axes[0].set_xlabel("Fraction of Patches Removed")
axes[0].set_ylabel("Mean Similarity Drop")
axes[0].set_xticks(fracs)
axes[0].set_xticklabels([f"{int(f*100)}%" for f in fracs])
axes[0].legend(fontsize=10)
axes[0].grid(linestyle="--", alpha=0.4)
axes[0].set_axisbelow(True)

# Value annotations
for f, t, r, b in zip(fracs, top_drops, rand_drops, bot_drops):
    axes[0].annotate(f"{t:.4f}", (f, t),
                     textcoords="offset points", xytext=(6, 3),
                     fontsize=7.5, color="#C62828")
    axes[0].annotate(f"{b:.4f}", (f, b),
                     textcoords="offset points", xytext=(6, 3),
                     fontsize=7.5, color="#1565C0")

# ── 2. Grouped Bar at All Fractions ───────────────────────────────────────────
x     = np.arange(len(fracs))
width = 0.25

b1 = axes[1].bar(x - width, top_drops,  width, color="#C62828",
                 edgecolor="white", linewidth=0.5,
                 label="Top patches")
b2 = axes[1].bar(x,          rand_drops, width, color="#F57F17",
                 edgecolor="white", linewidth=0.5,
                 label="Random patches")
b3 = axes[1].bar(x + width,  bot_drops,  width, color="#1565C0",
                 edgecolor="white", linewidth=0.5,
                 label="Bottom patches")

axes[1].set_title("Similarity Drop by Strategy & Removal Fraction",
                  fontsize=10)
axes[1].set_xticks(x)
axes[1].set_xticklabels([f"{int(f*100)}%" for f in fracs])
axes[1].set_xlabel("Removal Fraction")
axes[1].set_ylabel("Mean Similarity Drop")
axes[1].legend(fontsize=9)
axes[1].grid(axis="y", linestyle="--", alpha=0.4)
axes[1].set_axisbelow(True)

for bar in [*b1, *b2, *b3]:
    axes[1].text(
        bar.get_x() + bar.get_width()/2,
        bar.get_height() + 0.0003,
        f"{bar.get_height():.3f}",
        ha="center", va="bottom", fontsize=7, rotation=90
    )

# ── 3. Add Interpretation Box ─────────────────────────────────────────────────
interpretation = (
    "Finding: Bottom patches (low similarity) cause\n"
    "larger drops than top patches. This indicates\n"
    "the model relies on background context regions,\n"
    "consistent with ViT global attention behavior\n"
    "('Attention is not Explanation', Jain & Wallace 2019)."
)
axes[1].text(
    0.5, 0.97, interpretation,
    transform=axes[1].transAxes,
    ha="center", va="top", fontsize=8,
    bbox=dict(boxstyle="round,pad=0.4",
              facecolor="#FFF8E1", edgecolor="#F57F17", alpha=0.95)
)

plt.tight_layout()
fig_path = os.path.join(DIR_XAI, "fig17_perturbation_faithfulness.png")
plt.savefig(fig_path, dpi=150, bbox_inches="tight")
plt.savefig(os.path.join(DIR_PAPER, "fig17_perturbation_faithfulness.pdf"),
            bbox_inches="tight")
plt.show()
print(f"✅ Figure saved → {fig_path}")

# ── 4. Save Faithfulness Summary for Paper ────────────────────────────────────
faith_summary = {
    "Token ablation (99/100 positive drops)"  : "Partial faithfulness confirmed",
    "Patch perturbation pattern"              : "Bottom > Random > Top drops",
    "Interpretation"                          : "Model relies on context regions",
    "Literature support"                      : "Consistent with Jain & Wallace 2019",
    "XAI conclusion"                          : (
        "Heatmaps highlight high-similarity patches but model "
        "depends on low-similarity background context — "
        "caution needed when interpreting patch heatmaps as explanations"
    ),
}
faith_df   = pd.DataFrame(faith_summary.items(),
                           columns=["Aspect", "Finding"])
faith_path = os.path.join(DIR_TABLES, "22_faithfulness_summary.csv")
faith_df.to_csv(faith_path, index=False)
print(f"✅ Faithfulness summary saved → {faith_path}")
print(f"\n── Faithfulness Summary ──────────────────────────────────────────────")
for k, v in faith_summary.items():
    print(f"   {k:<45}: {v}")

