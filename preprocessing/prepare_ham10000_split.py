from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split


# ============================================================
# HAM10000 - CREATE TRAIN / VALIDATION / TEST SPLIT
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

METADATA_FILE = (
    ROOT
    / "data"
    / "raw"
    / "HAM10000"
    / "metadata"
    / "HAM10000_metadata.csv"
)

IMAGE_DIR = (
    ROOT
    / "data"
    / "raw"
    / "HAM10000"
    / "images"
)

OUTPUT_DIR = (
    ROOT
    / "data"
    / "processed"
    / "HAM10000"
    / "metadata"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

OUTPUT_FILE = (
    OUTPUT_DIR
    / "dataset_split_ham10000.csv"
)


# ============================================================
# LOAD METADATA
# ============================================================

print("=" * 70)
print("HAM10000 - DATASET SPLIT PREPARATION")
print("=" * 70)

print()
print("Loading metadata...")

df = pd.read_csv(
    METADATA_FILE
)

print(
    f"Metadata rows: {len(df)}"
)


# ============================================================
# VERIFY IMAGE FILES
# ============================================================

print()
print("VERIFYING IMAGE FILES")
print("-" * 70)

df["image_exists"] = df["image_id"].apply(
    lambda x: (
        IMAGE_DIR
        / f"{x}.jpg"
    ).exists()
)

missing = (
    (~df["image_exists"])
    .sum()
)

print(
    f"Images found   : {len(df) - missing}"
)

print(
    f"Images missing : {missing}"
)


if missing > 0:

    print()
    print("ERROR: Some images are missing.")

    print(
        df.loc[
            ~df["image_exists"],
            "image_id"
        ].head(20).tolist()
    )

    raise FileNotFoundError(
        "Missing HAM10000 images."
    )


df = df.drop(
    columns=["image_exists"]
)


# ============================================================
# CREATE BINARY LABEL
# ============================================================

print()
print("CREATING BINARY LABEL")
print("-" * 70)

df["binary_label"] = (
    df["dx"]
    .str.lower()
    .eq("mel")
    .astype(int)
)

df["binary_class"] = df[
    "binary_label"
].map(
    {
        0: "Non-melanoma",
        1: "Melanoma"
    }
)


# ============================================================
# DATASET NAME
# ============================================================

df["dataset"] = "HAM10000"


# ============================================================
# CLASS DISTRIBUTION
# ============================================================

print()
print("BINARY CLASS DISTRIBUTION")
print("-" * 70)

print(
    df["binary_class"]
    .value_counts()
)


print()
print("Binary label counts:")

print(
    df["binary_label"]
    .value_counts()
    .sort_index()
)


# ============================================================
# TRAIN / TEMP SPLIT
# ============================================================

print()
print("CREATING DATASET SPLIT")
print("-" * 70)

# 70% training
# 30% temporary set

train_df, temp_df = train_test_split(

    df,

    test_size=0.30,

    random_state=42,

    stratify=df["binary_label"]
)


# ============================================================
# VALIDATION / TEST SPLIT
# ============================================================

# Split temporary 50/50
#
# Final:
# Train      = 70%
# Validation = 15%
# Test       = 15%

val_df, test_df = train_test_split(

    temp_df,

    test_size=0.50,

    random_state=42,

    stratify=temp_df["binary_label"]
)


# ============================================================
# ASSIGN SPLIT LABELS
# ============================================================

train_df = train_df.copy()

val_df = val_df.copy()

test_df = test_df.copy()


train_df["split"] = "train"

val_df["split"] = "validation"

test_df["split"] = "test"


# ============================================================
# COMBINE
# ============================================================

final_df = pd.concat(

    [
        train_df,
        val_df,
        test_df
    ],

    ignore_index=True
)


# ============================================================
# SELECT FINAL COLUMNS
# ============================================================

final_df = final_df[
    [
        "image_id",
        "lesion_id",
        "dx",
        "dx_type",
        "age",
        "sex",
        "localization",
        "binary_label",
        "binary_class",
        "dataset",
        "split"
    ]
]


# ============================================================
# SORT
# ============================================================

final_df = final_df.sort_values(
    by="image_id"
).reset_index(
    drop=True
)


# ============================================================
# VERIFY SPLIT
# ============================================================

print()
print("FINAL SPLIT")
print("-" * 70)

print(
    final_df["split"]
    .value_counts()
)


print()
print("CLASS DISTRIBUTION BY SPLIT")
print("-" * 70)

print(
    pd.crosstab(
        final_df["split"],
        final_df["binary_class"]
    )
)


print()
print("BINARY LABEL DISTRIBUTION BY SPLIT")
print("-" * 70)

print(
    pd.crosstab(
        final_df["split"],
        final_df["binary_label"]
    )
)


# ============================================================
# VERIFY TOTAL
# ============================================================

if len(final_df) != 10015:

    raise ValueError(
        f"Expected 10015 rows, found {len(final_df)}"
    )


# ============================================================
# SAVE
# ============================================================

final_df.to_csv(
    OUTPUT_FILE,
    index=False
)


# ============================================================
# COMPLETE
# ============================================================

print()
print("=" * 70)
print("HAM10000 SPLIT CREATED SUCCESSFULLY")
print("=" * 70)

print()
print(
    f"Total       : {len(final_df)}"
)

print(
    f"Train       : {(final_df['split'] == 'train').sum()}"
)

print(
    f"Validation  : {(final_df['split'] == 'validation').sum()}"
)

print(
    f"Test        : {(final_df['split'] == 'test').sum()}"
)

print()
print(
    f"Saved to: {OUTPUT_FILE}"
)

print()
print("Done.")