import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split

print("=" * 60)
print("ISIC 2018 - LEAKAGE-CONTROLLED DATASET SPLIT")
print("=" * 60)

# ---------------------------------------------------------
# PATHS
# ---------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

LABEL_FILE = (
    ROOT
    / "data"
    / "processed"
    / "ISIC2018"
    / "metadata"
    / "labels_harmonized_isic2018.csv"
)

DUPLICATE_FILE = (
    ROOT
    / "data"
    / "processed"
    / "ISIC2018"
    / "metadata"
    / "duplicate_review_isic2018.csv"
)

OUTPUT_FILE = (
    ROOT
    / "data"
    / "processed"
    / "ISIC2018"
    / "metadata"
    / "dataset_split_isic2018.csv"
)

# ---------------------------------------------------------
# LOAD LABELS
# ---------------------------------------------------------

df = pd.read_csv(LABEL_FILE)

print(f"\nTotal labeled images: {len(df)}")

# ---------------------------------------------------------
# LOAD DUPLICATE REVIEW
# ---------------------------------------------------------

duplicate_groups = {}

if DUPLICATE_FILE.exists():

    dup = pd.read_csv(DUPLICATE_FILE)

    print(f"Duplicate review records: {len(dup)}")

    # Expected columns
    if "group_id" in dup.columns and "image" in dup.columns:

        for group_id, group in dup.groupby("group_id"):

            images = group["image"].astype(str).tolist()

            for image in images:
                duplicate_groups[image] = f"GROUP_{group_id}"

else:
    print("Duplicate review file not found.")
    dup = pd.DataFrame()


# ---------------------------------------------------------
# CREATE GROUP ID
# ---------------------------------------------------------

df["split_group"] = df["image"].astype(str).map(duplicate_groups)

# Images not belonging to duplicate groups get unique groups
missing_group = df["split_group"].isna()

df.loc[missing_group, "split_group"] = (
    "IMAGE_" + df.loc[missing_group, "image"].astype(str)
)

print(f"\nTotal split groups: {df['split_group'].nunique()}")

protected = df[df["split_group"].str.startswith("GROUP_")]

print(f"Images inside protected groups: {len(protected)}")

# ---------------------------------------------------------
# GROUP LEVEL DATA
# ---------------------------------------------------------

groups = (
    df.groupby("split_group")
    .agg(
        image_count=("image", "count"),
        melanoma_count=("binary_label", "sum")
    )
    .reset_index()
)

# Group-level binary label
groups["group_label"] = (
    groups["melanoma_count"] > 0
).astype(int)

# ---------------------------------------------------------
# FIRST SPLIT
# 70% TRAIN
# 30% TEMP
# ---------------------------------------------------------

train_groups, temp_groups = train_test_split(
    groups,
    test_size=0.30,
    random_state=42,
    stratify=groups["group_label"]
)

# ---------------------------------------------------------
# SECOND SPLIT
# TEMP -> 15% VALIDATION + 15% TEST
# ---------------------------------------------------------

validation_groups, test_groups = train_test_split(
    temp_groups,
    test_size=0.50,
    random_state=42,
    stratify=temp_groups["group_label"]
)

# ---------------------------------------------------------
# ASSIGN SPLITS
# ---------------------------------------------------------

group_to_split = {}

for group in train_groups["split_group"]:
    group_to_split[group] = "train"

for group in validation_groups["split_group"]:
    group_to_split[group] = "validation"

for group in test_groups["split_group"]:
    group_to_split[group] = "test"

df["split"] = df["split_group"].map(group_to_split)

# ---------------------------------------------------------
# CHECK
# ---------------------------------------------------------

print("\n" + "=" * 60)
print("SPLIT SUMMARY")
print("=" * 60)

counts = df["split"].value_counts()

for split_name in ["train", "validation", "test"]:

    count = counts.get(split_name, 0)
    percentage = count / len(df) * 100

    print(
        f"{split_name:<12}: "
        f"{count:5d} "
        f"({percentage:.2f}%)"
    )

# ---------------------------------------------------------
# CLASS DISTRIBUTION
# ---------------------------------------------------------

print("\n" + "=" * 60)
print("CLASS DISTRIBUTION BY SPLIT")
print("=" * 60)

distribution = pd.crosstab(
    df["split"],
    df["binary_class"]
)

print(distribution)

# ---------------------------------------------------------
# MELANOMA PERCENTAGE
# ---------------------------------------------------------

print("\nMelanoma percentage:")

for split_name in ["train", "validation", "test"]:

    subset = df[df["split"] == split_name]

    if len(subset) > 0:

        melanoma_percentage = (
            subset["binary_label"].mean() * 100
        )

        print(
            f"{split_name:<12}: "
            f"{melanoma_percentage:.2f}%"
        )

# ---------------------------------------------------------
# LEAKAGE CHECK
# ---------------------------------------------------------

print("\n" + "=" * 60)
print("LEAKAGE CHECK")
print("=" * 60)

group_split_counts = (
    df.groupby("split_group")["split"]
    .nunique()
)

leaking_groups = group_split_counts[
    group_split_counts > 1
]

if len(leaking_groups) == 0:

    print(
        "SUCCESS: No duplicate group appears "
        "in multiple splits."
    )

else:

    print(
        f"WARNING: {len(leaking_groups)} "
        "groups appear in multiple splits."
    )

# ---------------------------------------------------------
# REMOVE INTERNAL GROUP COLUMN
# ---------------------------------------------------------

df = df.drop(columns=["split_group"])

# ---------------------------------------------------------
# SAVE
# ---------------------------------------------------------

df.to_csv(
    OUTPUT_FILE,
    index=False
)

print("\n" + "=" * 60)
print("FINAL RESULT")
print("=" * 60)

print(f"Total images: {len(df)}")

for split_name in ["train", "validation", "test"]:

    print(
        f"{split_name.capitalize():<12}: "
        f"{(df['split'] == split_name).sum()}"
    )

print("\nSaved to:")
print(OUTPUT_FILE)

print("\nDone.")