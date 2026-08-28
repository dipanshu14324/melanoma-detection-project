from pathlib import Path
import numpy as np
import pandas as pd


# ============================================================
# ISIC 2018 - COMPLETE PIPELINE VERIFICATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

BASE = ROOT / "data" / "processed" / "ISIC2018"

METADATA_DIR = BASE / "metadata"

SPLIT_FILE = METADATA_DIR / "dataset_split_isic2018.csv"

MODEL_READY_DIR = BASE / "model_ready"

AUGMENTED_DIR = BASE / "augmented_train"


print("=" * 60)
print("ISIC 2018 - COMPLETE PIPELINE VERIFICATION")
print("=" * 60)


# ============================================================
# LOAD DATASET SPLIT
# ============================================================

df = pd.read_csv(SPLIT_FILE)

train_df = df[df["split"] == "train"]
val_df = df[df["split"] == "validation"]
test_df = df[df["split"] == "test"]

print()
print("DATASET SPLIT")
print("-" * 60)

print(f"Total images : {len(df)}")
print(f"Train        : {len(train_df)}")
print(f"Validation   : {len(val_df)}")
print(f"Test         : {len(test_df)}")


# ============================================================
# CLASS DISTRIBUTION
# ============================================================

print()
print("CLASS DISTRIBUTION")
print("-" * 60)

class_table = pd.crosstab(
    df["split"],
    df["binary_class"]
)

print(class_table)


# ============================================================
# MODEL-READY DATA
# ============================================================

print()
print("MODEL-READY DATA")
print("-" * 60)

model_ready_files = list(
    MODEL_READY_DIR.glob("*.npy")
)

valid_ids = set(
    df["image"].astype(str)
)

model_ready_ids = {
    p.stem
    for p in model_ready_files
}

missing_model_ready = valid_ids - model_ready_ids
extra_model_ready = model_ready_ids - valid_ids

print(
    f"Model-ready files found : {len(model_ready_files)}"
)

print(
    f"Missing model-ready     : {len(missing_model_ready)}"
)

print(
    f"Extra model-ready       : {len(extra_model_ready)}"
)


# ============================================================
# MODEL-READY ARRAY CHECK
# ============================================================

print()
print("MODEL-READY ARRAY CHECK")
print("-" * 60)

sample_checked = 0
shape_errors = 0
dtype_errors = 0
load_errors = 0

for path in model_ready_files[:20]:

    try:

        arr = np.load(
            path,
            allow_pickle=False
        )

        sample_checked += 1

        print(
            f"{path.name} -> "
            f"shape={arr.shape}, "
            f"dtype={arr.dtype}"
        )

        # Actual pipeline format is HWC
        if arr.shape != (224, 224, 3):

            shape_errors += 1

        if arr.dtype != np.float32:

            dtype_errors += 1

    except Exception as e:

        load_errors += 1

        print(
            f"ERROR: {path.name} -> {e}"
        )


print()
print(
    f"Sample arrays checked : {sample_checked}"
)

print(
    f"Shape errors          : {shape_errors}"
)

print(
    f"Dtype errors          : {dtype_errors}"
)

print(
    f"Load errors           : {load_errors}"
)


# ============================================================
# TRAINING AUGMENTATION
# ============================================================

print()
print("TRAINING AUGMENTATION")
print("-" * 60)

train_ids = set(
    train_df["image"].astype(str)
)

augmented_files = list(
    AUGMENTED_DIR.glob("*.npy")
)

augmented_ids = {
    p.stem.split("_aug")[0]
    for p in augmented_files
}

missing_augmented = train_ids - augmented_ids

wrong_augmented = augmented_ids - train_ids

print(
    f"Augmented files found : {len(augmented_files)}"
)

print(
    f"Training IDs          : {len(train_ids)}"
)

print(
    f"Missing augmentation  : {len(missing_augmented)}"
)

print(
    f"Non-training IDs      : {len(wrong_augmented)}"
)


# ============================================================
# DATA LEAKAGE CHECK
# ============================================================

print()
print("DATA LEAKAGE CHECK")
print("-" * 60)

train_ids = set(
    train_df["image"].astype(str)
)

val_ids = set(
    val_df["image"].astype(str)
)

test_ids = set(
    test_df["image"].astype(str)
)

train_val_overlap = train_ids & val_ids

train_test_overlap = train_ids & test_ids

val_test_overlap = val_ids & test_ids

print(
    f"Train/Validation overlap : "
    f"{len(train_val_overlap)}"
)

print(
    f"Train/Test overlap       : "
    f"{len(train_test_overlap)}"
)

print(
    f"Validation/Test overlap  : "
    f"{len(val_test_overlap)}"
)


# ============================================================
# FINAL CHECKS
# ============================================================

print()
print("=" * 60)
print("FINAL PIPELINE VERIFICATION")
print("=" * 60)

checks = {

    "Dataset total = 10015":
        len(df) == 10015,

    "Train = 7010":
        len(train_df) == 7010,

    "Validation = 1502":
        len(val_df) == 1502,

    "Test = 1503":
        len(test_df) == 1503,

    "Model-ready complete":
        len(missing_model_ready) == 0,

    "No extra model-ready":
        len(extra_model_ready) == 0,

    "Model-ready shape correct":
        shape_errors == 0,

    "Model-ready dtype correct":
        dtype_errors == 0,

    "Model-ready files readable":
        load_errors == 0,

    "Training augmentation complete":
        len(missing_augmented) == 0,

    "No non-training augmentation":
        len(wrong_augmented) == 0,

    "No train/validation leakage":
        len(train_val_overlap) == 0,

    "No train/test leakage":
        len(train_test_overlap) == 0,

    "No validation/test leakage":
        len(val_test_overlap) == 0
}


for name, result in checks.items():

    if result:

        print(
            f"PASS  - {name}"
        )

    else:

        print(
            f"FAIL  - {name}"
        )


print()

if all(checks.values()):

    print(
        "SUCCESS: ISIC 2018 preprocessing "
        "pipeline passed verification."
    )

else:

    print(
        "WARNING: Some pipeline checks failed."
    )

print()
print("Done.")