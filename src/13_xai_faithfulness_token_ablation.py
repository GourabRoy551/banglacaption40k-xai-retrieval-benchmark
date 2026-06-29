"""
Notebook section 13: XAI Faithfulness: Token Ablation

Generated from banglacaption40k-xai-retrieval-benchmark.ipynb. Run from the repository root.
Notebook-only shell and magic commands are preserved as comments.
"""

# %% Notebook cell 51
# ── Cell 13.1: Token Ablation Faithfulness Test ───────────────────────────────
# For each caption, remove one token at a time and measure similarity drop.
# If removing important tokens causes larger drops → explanation is faithful.
# We test on 100 samples for efficiency.

def token_ablation(image_path, caption, model, tokenizer,
                   preprocess, device):
    """
    For each token in the caption, compute similarity drop when removed.
    Returns: (tokens_list, similarity_drops, baseline_similarity)
    """
    model.eval()
    orig_img    = PILImage.open(image_path).convert("RGB")
    img_tensor  = preprocess(orig_img).unsqueeze(0).to(device)

    with torch.no_grad():
        # Baseline image embedding
        img_feat = model.encode_image(img_tensor).float()
        img_feat = F.normalize(img_feat, dim=-1)

        # Baseline full caption similarity
        full_tokens = tokenizer([caption]).to(device)
        full_text   = model.encode_text(full_tokens).float()
        full_text   = F.normalize(full_text, dim=-1)
        baseline_sim= float((img_feat @ full_text.T).squeeze())

        # Split caption into words
        words = caption.split()
        if len(words) < 2:
            return words, [0.0], baseline_sim

        # Ablate one word at a time
        sim_drops = []
        for i in range(len(words)):
            ablated    = " ".join(words[:i] + words[i+1:])
            abl_tokens = tokenizer([ablated]).to(device)
            abl_text   = model.encode_text(abl_tokens).float()
            abl_text   = F.normalize(abl_text, dim=-1)
            abl_sim    = float((img_feat @ abl_text.T).squeeze())
            drop       = baseline_sim - abl_sim
            sim_drops.append(drop)

    return words, sim_drops, baseline_sim

# ── 1. Run Token Ablation on 100 Test Samples ─────────────────────────────────
print("🔬 Running token ablation on 100 test samples ...")

N_ABLATION  = 100
ablation_samples = df_test.drop_duplicates("image_path").sample(
    n=N_ABLATION, random_state=SEED
).reset_index(drop=True)

all_ablation_results = []

for _, row in tqdm(
    ablation_samples.iterrows(),
    total=N_ABLATION,
    desc="Token ablation"
):
    # Get first caption for this image
    cap = df_test[df_test["image_path"] == row["image_path"]
                 ]["caption_normalized"].values[0]

    words, drops, baseline = token_ablation(
        row["full_path"], cap,
        model, tokenizer, preprocess_val, DEVICE
    )

    if len(words) >= 2:
        max_drop_idx  = int(np.argmax(drops))
        max_drop_word = words[max_drop_idx]
        max_drop_val  = drops[max_drop_idx]
        mean_drop     = float(np.mean(drops))

        all_ablation_results.append({
            "image_path"      : row["image_path"],
            "source"          : row["source"],
            "caption"         : cap,
            "n_words"         : len(words),
            "baseline_sim"    : round(baseline, 4),
            "max_drop"        : round(max_drop_val, 4),
            "max_drop_word"   : max_drop_word,
            "max_drop_idx"    : max_drop_idx,
            "mean_drop"       : round(mean_drop, 4),
            "all_drops"       : drops,
            "all_words"       : words,
        })

ablation_df = pd.DataFrame(all_ablation_results)
print(f"\n   Processed : {len(ablation_df)} samples")
print(f"\n── Token Ablation Statistics ─────────────────────────────────────────")
print(f"   Mean baseline similarity  : {ablation_df['baseline_sim'].mean():.4f}")
print(f"   Mean max drop per sample  : {ablation_df['max_drop'].mean():.4f}")
print(f"   Mean avg drop per sample  : {ablation_df['mean_drop'].mean():.4f}")
print(f"   Samples where max_drop > 0: "
      f"{(ablation_df['max_drop'] > 0).sum()} / {len(ablation_df)}")

# ── 2. Save Ablation Results ──────────────────────────────────────────────────
ablation_save = ablation_df.drop(columns=["all_drops", "all_words"])
ablation_path = os.path.join(DIR_TABLES, "20_token_ablation_results.csv")
ablation_save.to_csv(ablation_path, index=False)
print(f"\n✅ Token ablation results saved → {ablation_path}")

# ── 3. Plot Top-10 Most Impactful Words Across All Samples ────────────────────
from collections import defaultdict
word_drop_acc = defaultdict(list)

for _, row in ablation_df.iterrows():
    for word, drop in zip(row["all_words"], row["all_drops"]):
        word_drop_acc[word].append(drop)

# Compute mean drop per word (words appearing >= 3 times)
word_mean_drops = {
    w: np.mean(d) for w, d in word_drop_acc.items() if len(d) >= 3
}
top_words = sorted(word_mean_drops.items(),
                   key=lambda x: x[1], reverse=True)[:15]

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Token Ablation Faithfulness Analysis",
             fontsize=14, fontweight="bold", y=1.02)

# Left: Top words by mean similarity drop
words_list = [w for w, _ in top_words]
drops_list = [d for _, d in top_words]
colors_bar = ["#C62828" if d > 0 else "#1565C0" for d in drops_list]

bars = axes[0].barh(range(len(words_list)), drops_list,
                    color=colors_bar, edgecolor="white", linewidth=0.5)
axes[0].set_yticks(range(len(words_list)))
axes[0].set_yticklabels(words_list, fontsize=9, fontproperties=font_prop)
axes[0].set_xlabel("Mean Similarity Drop When Word Removed")
axes[0].set_title("Top 15 Words by Similarity Drop\n(higher = more important)",
                  fontsize=11)
axes[0].axvline(x=0, color="black", linewidth=0.8)
axes[0].grid(axis="x", linestyle="--", alpha=0.4)
axes[0].set_axisbelow(True)
for bar, val in zip(bars, drops_list):
    axes[0].text(val + 0.0002, bar.get_y() + bar.get_height()/2,
                 f"{val:.4f}", va="center", fontsize=7.5)

# Right: Distribution of max drops across all samples
axes[1].hist(ablation_df["max_drop"], bins=30,
             color="#5C6BC0", edgecolor="white", linewidth=0.4, alpha=0.85)
axes[1].axvline(ablation_df["max_drop"].mean(), color="red",
                linestyle="--", linewidth=1.5,
                label=f"Mean = {ablation_df['max_drop'].mean():.4f}")
axes[1].axvline(0, color="black", linewidth=0.8, linestyle="-")
axes[1].set_title("Distribution of Max Similarity Drop\nper Sample",
                  fontsize=11)
axes[1].set_xlabel("Max Similarity Drop")
axes[1].set_ylabel("Number of Samples")
axes[1].legend(fontsize=10)
axes[1].grid(axis="y", linestyle="--", alpha=0.4)
axes[1].set_axisbelow(True)

plt.tight_layout()
fig_path = os.path.join(DIR_XAI, "fig16_token_ablation.png")
plt.savefig(fig_path, dpi=150, bbox_inches="tight")
plt.savefig(os.path.join(DIR_PAPER, "fig16_token_ablation.pdf"),
            bbox_inches="tight")
plt.show()
print(f"✅ Figure saved → {fig_path}")

