"""
Notebook section 3: Data Cleaning & Preprocessing

Generated from banglacaption40k-xai-retrieval-benchmark.ipynb. Run from the repository root.
Notebook-only shell and magic commands are preserved as comments.
"""

# %% Notebook cell 11
# ── Cell 3.1: Remove Invalid Rows & Duplicates ────────────────────────────────
# Based on Cell 2.3 findings:
#   - 3 rows have missing image files (corrupted filenames in Bornon)
#   - We use image_path as unique identifier (not image_id)
# This cell removes invalid rows and exact duplicate rows cleanly.

print(f"📊 Starting shape: {df.shape[0]:,} rows × {df.shape[1]} columns")

# ── 1. Remove Rows with Missing Image Files ────────────────────────────────────
df_clean = df[df["file_exists"] == True].copy()
removed_missing = len(df) - len(df_clean)
print(f"\n✅ Removed {removed_missing} rows with missing image files")
print(f"   Remaining: {len(df_clean):,} rows")

# ── 2. Remove Exact Duplicate Rows (same image_path + same caption) ────────────
before_dedup = len(df_clean)
df_clean = df_clean.drop_duplicates(subset=["image_path", "caption"]).copy()
removed_dedup = before_dedup - len(df_clean)
print(f"\n✅ Removed {removed_dedup:,} exact duplicate (image_path + caption) rows")
print(f"   Remaining: {len(df_clean):,} rows")

# ── 3. Reset Index ─────────────────────────────────────────────────────────────
df_clean = df_clean.reset_index(drop=True)
print(f"\n✅ Index reset. Final shape: {df_clean.shape[0]:,} rows × {df_clean.shape[1]} columns")

# ── 4. Verify Source Distribution After Cleaning ──────────────────────────────
print("\n── Source Distribution After Cleaning ────────────────────────────────")
source_after = df_clean["source"].value_counts()
print(source_after)

# ── 5. Verify Unique image_paths After Cleaning ───────────────────────────────
print("\n── Unique image_paths After Cleaning ─────────────────────────────────")
print(f"   Unique image_paths : {df_clean['image_path'].nunique():,}")
print(f"   Unique image_ids   : {df_clean['image_id'].nunique():,}")

# ── 6. Save Cleaning Report ────────────────────────────────────────────────────
cleaning_report = {
    "Original rows"                  : len(df),
    "Removed (missing image)"        : int(removed_missing),
    "Removed (exact duplicates)"     : int(removed_dedup),
    "Final rows"                     : len(df_clean),
    "Final unique image_paths"       : int(df_clean["image_path"].nunique()),
    "Final unique image_ids"         : int(df_clean["image_id"].nunique()),
    "biboron rows"                   : int((df_clean["source"] == "biboron").sum()),
    "bnature rows"                   : int((df_clean["source"] == "bnature").sum()),
    "bornon rows"                    : int((df_clean["source"] == "bornon").sum()),
}

cleaning_df = pd.DataFrame(cleaning_report.items(), columns=["Property", "Value"])
cleaning_path = os.path.join(DIR_TABLES, "05_cleaning_report.csv")
cleaning_df.to_csv(cleaning_path, index=False)
print(f"\n✅ Cleaning report saved → {cleaning_path}")

# ── 7. Drop helper columns not needed further ─────────────────────────────────
# Keep full_path as it will be reused in image loading later
print(f"\n── Columns in df_clean: {list(df_clean.columns)}")

# %% Notebook cell 12
# ── Cell 3.2: Bengali Text Normalization ──────────────────────────────────────
# Bengali text can have Unicode inconsistencies, extra whitespace,
# invisible characters, and mixed punctuation. This cell normalizes
# all captions for consistent tokenization during model training.

import unicodedata
import re

# ── 1. Define Bengali Normalization Function ───────────────────────────────────
def normalize_bengali(text):
    """
    Normalize Bengali caption text:
    1. Unicode NFC normalization (canonical decomposition + composition)
    2. Remove zero-width characters (common in Bengali Unicode)
    3. Strip leading/trailing whitespace
    4. Collapse multiple spaces into one
    5. Remove non-Bengali/non-ASCII punctuation artifacts
    """
    if not isinstance(text, str):
        return ""

    # Step 1: Unicode NFC normalization
    text = unicodedata.normalize("NFC", text)

    # Step 2: Remove zero-width non-joiner, zero-width joiner,
    #         zero-width space, and other invisible Unicode chars
    text = re.sub(r'[\u200b\u200c\u200d\u200e\u200f\ufeff]', '', text)

    # Step 3: Strip leading/trailing whitespace
    text = text.strip()

    # Step 4: Collapse multiple spaces/tabs into a single space
    text = re.sub(r'\s+', ' ', text)

    # Step 5: Remove null bytes or control characters
    text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]', '', text)

    return text

# ── 2. Apply Normalization to All Captions ────────────────────────────────────
print("🔤 Normalizing Bengali captions ...")
tqdm.pandas(desc="Normalizing captions")
df_clean["caption_normalized"] = df_clean["caption"].progress_apply(normalize_bengali)

# ── 3. Check How Many Captions Changed After Normalization ────────────────────
changed_mask = df_clean["caption"] != df_clean["caption_normalized"]
changed_count = changed_mask.sum()
print(f"\n   Total captions          : {len(df_clean):,}")
print(f"   Captions changed        : {changed_count:,}")
print(f"   Captions unchanged      : {len(df_clean) - changed_count:,}")

# ── 4. Show Sample Changes ────────────────────────────────────────────────────
if changed_count > 0:
    print("\n── Sample Normalized Changes ─────────────────────────────────────────")
    changed_samples = df_clean[changed_mask][["caption", "caption_normalized"]].head(10)
    for i, row in changed_samples.iterrows():
        print(f"\n   Original   : {repr(row['caption'])}")
        print(f"   Normalized : {repr(row['caption_normalized'])}")

# ── 5. Check for Empty Captions After Normalization ───────────────────────────
empty_after_norm = (df_clean["caption_normalized"].str.strip() == "").sum()
print(f"\n   Empty captions after normalization: {empty_after_norm}")

if empty_after_norm > 0:
    print("   ⚠️  Removing empty captions ...")
    df_clean = df_clean[df_clean["caption_normalized"].str.strip() != ""].copy()
    df_clean = df_clean.reset_index(drop=True)
    print(f"   Remaining rows: {len(df_clean):,}")

# ── 6. Recompute word_count and char_count on Normalized Caption ───────────────
print("\n🔢 Recomputing word and character counts on normalized captions ...")
tqdm.pandas(desc="Recomputing word counts")
df_clean["word_count_norm"] = df_clean["caption_normalized"].progress_apply(
    lambda x: len(x.split())
)
tqdm.pandas(desc="Recomputing char counts")
df_clean["char_count_norm"] = df_clean["caption_normalized"].progress_apply(len)

print("\n── Normalized Caption Statistics ─────────────────────────────────────")
print(df_clean[["word_count_norm", "char_count_norm"]].describe().round(2))

# ── 7. Save Normalization Report ──────────────────────────────────────────────
norm_report = {
    "Total captions"              : len(df_clean),
    "Captions changed"            : int(changed_count),
    "Empty captions after norm"   : int(empty_after_norm),
    "Mean word count (normalized)": round(df_clean["word_count_norm"].mean(), 2),
    "Mean char count (normalized)": round(df_clean["char_count_norm"].mean(), 2),
    "Max word count (normalized)" : int(df_clean["word_count_norm"].max()),
    "Min word count (normalized)" : int(df_clean["word_count_norm"].min()),
}

norm_df = pd.DataFrame(norm_report.items(), columns=["Property", "Value"])
norm_path = os.path.join(DIR_TABLES, "06_normalization_report.csv")
norm_df.to_csv(norm_path, index=False)
print(f"\n✅ Normalization report saved → {norm_path}")
print(f"\n── Final df_clean columns: {list(df_clean.columns)}")

# %% Notebook cell 13
# ── Cell 3.3: Filter Captions by Length & Save Clean DataFrame ────────────────
# Remove captions that are too short (likely noise) or extremely long (outliers).
# Then save the final clean dataframe as the master CSV for all experiments.

# ── 1. Analyze Caption Length Distribution Before Filtering ───────────────────
print("── Caption Length Distribution (word count) ──────────────────────────")
print(df_clean["word_count_norm"].value_counts().sort_index().head(20))

# ── 2. Define Filtering Thresholds ────────────────────────────────────────────
# Min 3 words: below this is likely noise or incomplete caption
# Max 50 words: above this are extreme outliers (top ~0.1%)
MIN_WORDS = 3
MAX_WORDS = 50

print(f"\n── Applying word count filter: {MIN_WORDS} ≤ words ≤ {MAX_WORDS} ────────────")

before_filter = len(df_clean)
too_short = (df_clean["word_count_norm"] < MIN_WORDS).sum()
too_long  = (df_clean["word_count_norm"] > MAX_WORDS).sum()

df_clean = df_clean[
    (df_clean["word_count_norm"] >= MIN_WORDS) &
    (df_clean["word_count_norm"] <= MAX_WORDS)
].copy().reset_index(drop=True)

after_filter = len(df_clean)

print(f"\n   Rows before filter  : {before_filter:,}")
print(f"   Removed (too short) : {too_short:,}  (< {MIN_WORDS} words)")
print(f"   Removed (too long)  : {too_long:,}  (> {MAX_WORDS} words)")
print(f"   Rows after filter   : {after_filter:,}")

# ── 3. Final Source Distribution After All Cleaning ───────────────────────────
print("\n── Final Source Distribution ─────────────────────────────────────────")
final_source = df_clean["source"].value_counts()
print(final_source)
print(f"\n   Total unique image_paths : {df_clean['image_path'].nunique():,}")
print(f"   Total unique image_ids   : {df_clean['image_id'].nunique():,}")

# ── 4. Captions Per Image After Cleaning ──────────────────────────────────────
print("\n── Captions Per image_path After Cleaning ────────────────────────────")
caps_per_path = df_clean.groupby("image_path").size()
print(f"   Min : {caps_per_path.min()}")
print(f"   Max : {caps_per_path.max()}")
print(f"   Mean: {caps_per_path.mean():.2f}")

# ── 5. Select and Reorder Final Columns ───────────────────────────────────────
# Keep only columns needed for experiments + paper
df_clean = df_clean[[
    "uid", "image_id", "image_path", "image_folder",
    "caption", "caption_normalized", "source",
    "word_count_norm", "char_count_norm", "sentence_count",
    "full_path"
]].copy()

print(f"\n── Final columns: {list(df_clean.columns)}")

# ── 6. Save Master Clean CSV ───────────────────────────────────────────────────
master_csv_path = os.path.join(DIR_TABLES, "07_master_clean.csv")
df_clean.to_csv(master_csv_path, index=False)
print(f"\n✅ Master clean CSV saved → {master_csv_path}")
print(f"   Final shape: {df_clean.shape[0]:,} rows × {df_clean.shape[1]} columns")

# ── 7. Save Final Cleaning Summary for Paper ──────────────────────────────────
final_summary = {
    "Original rows"                  : 217548,
    "After removing missing images"  : 217545,
    "After removing exact duplicates": 217545,
    "After normalization"            : 217545,
    "After length filtering"         : after_filter,
    "Final unique image_paths"       : int(df_clean["image_path"].nunique()),
    "Final unique image_ids"         : int(df_clean["image_id"].nunique()),
    "Min word count"                 : int(df_clean["word_count_norm"].min()),
    "Max word count"                 : int(df_clean["word_count_norm"].max()),
    "Mean word count"                : round(df_clean["word_count_norm"].mean(), 2),
    "biboron rows"                   : int((df_clean["source"] == "biboron").sum()),
    "bnature rows"                   : int((df_clean["source"] == "bnature").sum()),
    "bornon rows"                    : int((df_clean["source"] == "bornon").sum()),
}

final_summary_df = pd.DataFrame(final_summary.items(), columns=["Property", "Value"])
final_summary_path = os.path.join(DIR_TABLES, "08_final_cleaning_summary.csv")
final_summary_df.to_csv(final_summary_path, index=False)
print(f"✅ Final cleaning summary saved → {final_summary_path}")

