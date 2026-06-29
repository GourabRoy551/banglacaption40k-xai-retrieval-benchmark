"""
Notebook section 2: Data Loading & Initial Inspection

Generated from banglacaption40k-xai-retrieval-benchmark.ipynb. Run from the repository root.
Notebook-only shell and magic commands are preserved as comments.
"""

# %% Notebook cell 7
# ── Cell 2.1: Load captions.csv and Initial Inspection ────────────────────────
# Load the main CSV file, inspect its structure, data types, shape,
# and save a summary table for the paper.

# ── 1. Load CSV ───────────────────────────────────────────────────────────────
print("Loading captions.csv ...")
df = pd.read_csv(CSV_PATH)

print(f"\n✅ Loaded successfully.")
print(f"   Shape       : {df.shape[0]:,} rows × {df.shape[1]} columns")
print(f"   Columns     : {list(df.columns)}")

# ── 2. Data Types & Non-Null Counts ───────────────────────────────────────────
print("\n── Column Info ───────────────────────────────────────────────────────")
print(df.dtypes)

print("\n── Null Value Counts ─────────────────────────────────────────────────")
null_counts = df.isnull().sum()
print(null_counts)

# ── 3. Preview First 5 Rows ───────────────────────────────────────────────────
print("\n── First 5 Rows ──────────────────────────────────────────────────────")
print(df.head())

# ── 4. Preview Last 5 Rows ────────────────────────────────────────────────────
print("\n── Last 5 Rows ───────────────────────────────────────────────────────")
print(df.tail())

# ── 5. Basic Statistics for Numeric Columns ───────────────────────────────────
print("\n── Numeric Column Statistics ─────────────────────────────────────────")
print(df.describe())

# ── 6. Unique Value Counts for Key Columns ────────────────────────────────────
print("\n── Unique Value Counts ───────────────────────────────────────────────")
for col in tqdm(["source", "image_id", "image_path", "image_folder"], desc="Counting uniques"):
    if col in df.columns:
        print(f"   {col:<20}: {df[col].nunique():,} unique values")

# ── 7. Source Distribution ────────────────────────────────────────────────────
print("\n── Source Distribution ───────────────────────────────────────────────")
source_counts = df["source"].value_counts()
print(source_counts)

# ── 8. Captions Per Image ─────────────────────────────────────────────────────
print("\n── Captions Per Image ────────────────────────────────────────────────")
captions_per_image = df.groupby("image_id").size()
print(f"   Min captions per image  : {captions_per_image.min()}")
print(f"   Max captions per image  : {captions_per_image.max()}")
print(f"   Mean captions per image : {captions_per_image.mean():.2f}")
print(f"   Images with >1 caption  : {(captions_per_image > 1).sum():,}")

# ── 9. Save Initial Inspection Summary ────────────────────────────────────────
summary = {
    "Total Rows"              : df.shape[0],
    "Total Columns"           : df.shape[1],
    "Unique image_id"         : df["image_id"].nunique() if "image_id" in df.columns else "N/A",
    "Unique image_path"       : df["image_path"].nunique() if "image_path" in df.columns else "N/A",
    "Null Values (total)"     : int(df.isnull().sum().sum()),
    "Min captions per image"  : int(captions_per_image.min()),
    "Max captions per image"  : int(captions_per_image.max()),
    "Mean captions per image" : round(float(captions_per_image.mean()), 2),
}

summary_df = pd.DataFrame(summary.items(), columns=["Property", "Value"])
summary_path = os.path.join(DIR_TABLES, "01_initial_inspection_summary.csv")
summary_df.to_csv(summary_path, index=False)
print(f"\n✅ Inspection summary saved → {summary_path}")

# Save source distribution table
source_df = source_counts.reset_index()
source_df.columns = ["Source", "Count"]
source_path = os.path.join(DIR_TABLES, "02_source_distribution.csv")
source_df.to_csv(source_path, index=False)
print(f"✅ Source distribution saved → {source_path}")

# %% Notebook cell 8
# ── Cell 2.2: Investigate image_id vs image_path Mismatch ─────────────────────
# We noticed 39,786 unique image_ids but 43,871 unique image_paths.
# This means some image_ids map to MORE than one image_path.
# This is critical — we must understand this before building splits.

# ── 1. Find image_ids with multiple image_paths ────────────────────────────────
print("🔍 Investigating image_id → image_path mapping ...\n")

id_to_paths = df.groupby("image_id")["image_path"].nunique()

# How many image_ids have more than one path?
multi_path_ids = id_to_paths[id_to_paths > 1]
print(f"   Total unique image_ids          : {df['image_id'].nunique():,}")
print(f"   Total unique image_paths        : {df['image_path'].nunique():,}")
print(f"   image_ids with >1 image_path    : {len(multi_path_ids):,}")
print(f"   image_ids with exactly 1 path   : {(id_to_paths == 1).sum():,}")

# ── 2. Show Examples of Multi-Path image_ids ──────────────────────────────────
print("\n── Sample image_ids with multiple image_paths ────────────────────────")
sample_multi = multi_path_ids.head(10).index.tolist()
for img_id in tqdm(sample_multi, desc="Inspecting multi-path IDs"):
    paths = df[df["image_id"] == img_id]["image_path"].unique()
    sources = df[df["image_id"] == img_id]["source"].unique()
    print(f"\n   image_id : {img_id}")
    print(f"   paths    : {list(paths)}")
    print(f"   sources  : {list(sources)}")

# ── 3. Check if Same image_id Appears in Multiple Sources ─────────────────────
print("\n── image_ids appearing in multiple sources ───────────────────────────")
id_to_sources = df.groupby("image_id")["source"].nunique()
cross_source_ids = id_to_sources[id_to_sources > 1]
print(f"   image_ids in >1 source : {len(cross_source_ids):,}")

if len(cross_source_ids) > 0:
    print("\n   Sample cross-source image_ids:")
    for img_id in cross_source_ids.head(5).index.tolist():
        rows = df[df["image_id"] == img_id][["image_id", "image_path", "source"]].drop_duplicates()
        print(rows.to_string(index=False))
        print()

# ── 4. Check image_folder vs source consistency ────────────────────────────────
print("\n── image_folder vs source consistency ────────────────────────────────")
folder_source = df.groupby(["image_folder", "source"]).size().reset_index(name="count")
print(folder_source.to_string(index=False))

# ── 5. Save mismatch report ────────────────────────────────────────────────────
mismatch_report = {
    "Unique image_ids"               : int(df["image_id"].nunique()),
    "Unique image_paths"             : int(df["image_path"].nunique()),
    "image_ids with >1 image_path"   : int(len(multi_path_ids)),
    "image_ids in >1 source"         : int(len(cross_source_ids)),
}

mismatch_df = pd.DataFrame(mismatch_report.items(), columns=["Property", "Value"])
mismatch_path = os.path.join(DIR_TABLES, "03_imageid_path_mismatch.csv")
mismatch_df.to_csv(mismatch_path, index=False)
print(f"\n✅ Mismatch report saved → {mismatch_path}")

# %% Notebook cell 9
# ── Cell 2.3: Verify Actual Image File Existence ──────────────────────────────
# Before any experiment, we must confirm which image_paths actually exist
# on disk. Missing images must be removed to avoid runtime errors later.
# We use image_path (not image_id) as the true unique identifier from now on.

from tqdm import tqdm

# ── 1. Build Full Disk Paths and Check Existence ──────────────────────────────
print("🔍 Checking image file existence on disk ...\n")

# Full path = DATASET_ROOT + "/" + image_path (which is e.g. "Biboron/1000092795.jpg")
tqdm.pandas(desc="Checking image paths")
df["full_path"] = df["image_path"].apply(lambda x: os.path.join(DATASET_ROOT, x))
df["file_exists"] = df["full_path"].progress_apply(os.path.exists)

# ── 2. Summary ────────────────────────────────────────────────────────────────
total        = len(df)
exists_count = df["file_exists"].sum()
missing_count= total - exists_count

print(f"\n   Total rows              : {total:,}")
print(f"   Rows with existing image: {exists_count:,}")
print(f"   Rows with missing image : {missing_count:,}")
print(f"   Missing percentage      : {missing_count/total*100:.2f}%")

# ── 3. Show Sample Missing Rows (if any) ──────────────────────────────────────
if missing_count > 0:
    print("\n── Sample Missing image_paths ────────────────────────────────────────")
    missing_df = df[df["file_exists"] == False]
    print(missing_df[["image_id", "image_path", "source"]].head(10).to_string(index=False))

    # Missing breakdown by source
    print("\n── Missing Count by Source ───────────────────────────────────────────")
    print(missing_df["source"].value_counts())
else:
    print("\n✅ All image files exist on disk. No missing files.")

# ── 4. Check Unique image_paths (our new unique ID) ───────────────────────────
print("\n── Unique image_path counts (our true unique image identifier) ────────")
unique_paths_total   = df["image_path"].nunique()
unique_paths_exist   = df[df["file_exists"] == True]["image_path"].nunique()
print(f"   Total unique image_paths    : {unique_paths_total:,}")
print(f"   Existing unique image_paths : {unique_paths_exist:,}")

# ── 5. Save File Existence Report ─────────────────────────────────────────────
existence_report = {
    "Total rows"                : total,
    "Rows with existing image"  : int(exists_count),
    "Rows with missing image"   : int(missing_count),
    "Missing percentage"        : round(missing_count / total * 100, 2),
    "Unique image_paths total"  : int(unique_paths_total),
    "Unique image_paths exist"  : int(unique_paths_exist),
}

existence_df = pd.DataFrame(existence_report.items(), columns=["Property", "Value"])
existence_path = os.path.join(DIR_TABLES, "04_file_existence_report.csv")
existence_df.to_csv(existence_path, index=False)
print(f"\n✅ File existence report saved → {existence_path}")

# ── 6. KEY DECISION: Use image_path as unique identifier from now on ───────────
print("\n── Key Decision ──────────────────────────────────────────────────────")
print("   ✅ Using 'image_path' as the unique image identifier (not image_id)")
print("      Reason: 4,085 image_ids share filenames across BNature & Bornon")
print("      image_path = folder/filename and is always unique per physical image")

