from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent

INPUT_FILE = (
    ROOT
    / "data"
    / "processed"
    / "PH2"
    / "metadata"
    / "ph2_metadata.csv"
)

OUTPUT_FILE = (
    ROOT
    / "data"
    / "processed"
    / "PH2"
    / "metadata"
    / "dataset_split_ph2.csv"
)

RANDOM_STATE = 42

print("=" * 70)
print("PH2 DATASET - STRATIFIED TRAIN/VALIDATION/TEST SPLIT")
print("=" * 70)

df = pd.read_csv(INPUT_FILE)

print()
print("Total samples:", len(df))

print()
print("Original class distribution:")
print(df["binary_class"].value_counts())

# ------------------------------------------------------------
# FIRST SPLIT
# 70% TRAIN
# 30% TEMPORARY
# ------------------------------------------------------------

train_df, temp_df = train_test_split(
    df,
    test_size=0.30,
    stratify=df["binary_label"],
    random_state=RANDOM_STATE
)

# ------------------------------------------------------------
# SECOND SPLIT
# TEMPORARY -> 15% VALIDATION + 15% TEST
# ------------------------------------------------------------

val_df, test_df = train_test_split(
    temp_df,
    test_size=0.50,
    stratify=temp_df["binary_label"],
    random_state=RANDOM_STATE
)

# ------------------------------------------------------------
# ADD SPLIT COLUMN
# ------------------------------------------------------------

train_df = train_df.copy()
val_df = val_df.copy()
test_df = test_df.copy()

train_df["split"] = "train"
val_df["split"] = "validation"
test_df["split"] = "test"

# ------------------------------------------------------------
# COMBINE
# ------------------------------------------------------------

split_df = pd.concat(
    [train_df, val_df, test_df],
    ignore_index=True
)

# Shuffle final dataframe
split_df = split_df.sample(
    frac=1,
    random_state=RANDOM_STATE
).reset_index(drop=True)

# ------------------------------------------------------------
# SAVE
# ------------------------------------------------------------

split_df.to_csv(
    OUTPUT_FILE,
    index=False
)

# ------------------------------------------------------------
# REPORT
# ------------------------------------------------------------

print()
print("=" * 70)
print("SPLIT COMPLETE")
print("=" * 70)

print()
print("Train:", len(train_df))
print("Validation:", len(val_df))
print("Test:", len(test_df))

print()
print("TRAIN CLASS DISTRIBUTION")
print(train_df["binary_class"].value_counts())

print()
print("VALIDATION CLASS DISTRIBUTION")
print(val_df["binary_class"].value_counts())

print()
print("TEST CLASS DISTRIBUTION")
print(test_df["binary_class"].value_counts())

print()
print("Output:")
print(OUTPUT_FILE)

print()
print("Done.")