"""
Notebook section 4: Train/Val/Test Split

Generated from banglacaption40k-xai-retrieval-benchmark.ipynb. Run from the repository root.
Notebook-only shell and magic commands are preserved as comments.
"""

# %% Notebook cell 15
# ── Cell 4.1: Create Stratified Train/Val/Test Split ──────────────────────────
# CRITICAL RULES for this split:
#   1. Split by unique image_path (not by row) to prevent image leakage
#   2. Stratify by source so each split has proportional biboron/bnature/bornon
#   3. Ratio: 70% train / 15% val / 15% test (standard for retrieval benchmarks)
#   4. Fixed random seed = 42 for full reproducibility
#   5. Save split CSVs immediately for reuse across all experiments

from sklearn.model_selection import train_test_split

# ── 1. Get Unique image_paths with Their Source (for stratification) ───────────
print("🔀 Creating stratified train/val/test split ...\n")

# One row per unique image_path with its source label
unique_images = df_clean[["image_path", "source"]].drop_duplicates(
    subset="image_path"
).reset_index(drop=True)

print(f"   Total unique image_paths to split : {len(unique_images):,}")
print(f"\n── Source distribution in unique images ──────────────────────────────")
print(unique_images["source"].value_counts())

# ── 2. First Split: Train (70%) vs Temp (30%) ─────────────────────────────────
train_imgs, temp_imgs = train_test_split(
    unique_images,
    test_size=0.30,
    random_state=SEED,
    stratify=unique_images["source"]
)

# ── 3. Second Split: Val (15%) vs Test (15%) from Temp (30%) ──────────────────
val_imgs, test_imgs = train_test_split(
    temp_imgs,
    test_size=0.50,          # 50% of 30% = 15% of total
    random_state=SEED,
    stratify=temp_imgs["source"]
)

print(f"\n── Split Sizes (unique image_paths) ──────────────────────────────────")
print(f"   Train : {len(train_imgs):,}  ({len(train_imgs)/len(unique_images)*100:.1f}%)")
print(f"   Val   : {len(val_imgs):,}   ({len(val_imgs)/len(unique_images)*100:.1f}%)")
print(f"   Test  : {len(test_imgs):,}   ({len(test_imgs)/len(unique_images)*100:.1f}%)")

# ── 4. Verify Stratification Per Source ───────────────────────────────────────
print("\n── Source Distribution Per Split ─────────────────────────────────────")
for split_name, split_df in tqdm(
    [("Train", train_imgs), ("Val", val_imgs), ("Test", test_imgs)],
    desc="Verifying splits"
):
    counts = split_df["source"].value_counts()
    total  = len(split_df)
    print(f"\n   {split_name} ({total:,} images):")
    for src, cnt in counts.items():
        print(f"      {src:<10}: {cnt:,}  ({cnt/total*100:.1f}%)")

# ── 5. Map Splits Back to Full Caption Rows ───────────────────────────────────
# Each image_path maps to multiple caption rows
train_paths = set(train_imgs["image_path"])
val_paths   = set(val_imgs["image_path"])
test_paths  = set(test_imgs["image_path"])

df_train = df_clean[df_clean["image_path"].isin(train_paths)].copy().reset_index(drop=True)
df_val   = df_clean[df_clean["image_path"].isin(val_paths)].copy().reset_index(drop=True)
df_test  = df_clean[df_clean["image_path"].isin(test_paths)].copy().reset_index(drop=True)

print(f"\n── Full Caption Row Counts Per Split ─────────────────────────────────")
print(f"   Train rows : {len(df_train):,}")
print(f"   Val rows   : {len(df_val):,}")
print(f"   Test rows  : {len(df_test):,}")
print(f"   Total      : {len(df_train)+len(df_val)+len(df_test):,}  "
      f"(expected {len(df_clean):,})")

# ── 6. Verify No Image Leakage Between Splits ─────────────────────────────────
print("\n── Leakage Check ─────────────────────────────────────────────────────")
train_val_overlap   = train_paths & val_paths
train_test_overlap  = train_paths & test_paths
val_test_overlap    = val_paths   & test_paths

print(f"   Train ∩ Val  : {len(train_val_overlap)}  (must be 0)")
print(f"   Train ∩ Test : {len(train_test_overlap)}  (must be 0)")
print(f"   Val   ∩ Test : {len(val_test_overlap)}  (must be 0)")

if len(train_val_overlap) == len(train_test_overlap) == len(val_test_overlap) == 0:
    print("\n   ✅ Zero leakage confirmed across all splits!")
else:
    print("\n   ❌ Leakage detected! Check split logic.")

# ── 7. Add Split Label Column and Save CSVs ───────────────────────────────────
df_train["split"] = "train"
df_val["split"]   = "val"
df_test["split"]  = "test"

train_path = os.path.join(DIR_SPLITS, "train.csv")
val_path   = os.path.join(DIR_SPLITS, "val.csv")
test_path  = os.path.join(DIR_SPLITS, "test.csv")

df_train.to_csv(train_path, index=False)
df_val.to_csv(val_path,     index=False)
df_test.to_csv(test_path,   index=False)

print(f"\n✅ Splits saved:")
print(f"   {train_path}")
print(f"   {val_path}")
print(f"   {test_path}")

# ── 8. Save Split Summary Table for Paper ─────────────────────────────────────
split_summary_rows = []
for split_name, split_df, img_set in [
    ("Train", df_train, train_paths),
    ("Val",   df_val,   val_paths),
    ("Test",  df_test,  test_paths),
]:
    split_summary_rows.append({
        "Split"           : split_name,
        "Unique Images"   : len(img_set),
        "Total Captions"  : len(split_df),
        "Biboron Images"  : (split_df.drop_duplicates("image_path")["source"] == "biboron").sum(),
        "BNature Images"  : (split_df.drop_duplicates("image_path")["source"] == "bnature").sum(),
        "Bornon Images"   : (split_df.drop_duplicates("image_path")["source"] == "bornon").sum(),
        "Avg Captions/Img": round(len(split_df) / len(img_set), 2),
    })

split_summary_df = pd.DataFrame(split_summary_rows)
split_summary_path = os.path.join(DIR_TABLES, "09_split_summary.csv")
split_summary_df.to_csv(split_summary_path, index=False)

print(f"\n✅ Split summary saved → {split_summary_path}")
print(f"\n── Split Summary Table ───────────────────────────────────────────────")
print(split_summary_df.to_string(index=False))

