from pathlib import Path
import pandas as pd


# ============================================================
# ISIC 2018 - LABEL HARMONIZATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "ISIC2018"
    / "metadata"
    / "ISIC2018_Task3_Training_GroundTruth.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "ISIC2018"
    / "metadata"
)

OUTPUT_FILE = OUTPUT_DIR / "labels_harmonized_isic2018.csv"


print("=" * 60)
print("ISIC 2018 - LABEL HARMONIZATION")
print("=" * 60)

# ------------------------------------------------------------
# LOAD ORIGINAL METADATA
# ------------------------------------------------------------

df = pd.read_csv(INPUT_FILE)

print("\nOriginal dataset shape:")
print(df.shape)

print("\nOriginal columns:")
print(list(df.columns))


# ------------------------------------------------------------
# ORIGINAL DIAGNOSIS
# ------------------------------------------------------------

diagnosis_columns = [
    "MEL",
    "NV",
    "BCC",
    "AKIEC",
    "BKL",
    "DF",
    "VASC"
]


def get_original_diagnosis(row):

    for diagnosis in diagnosis_columns:

        if row[diagnosis] == 1:
            return diagnosis

    return "UNKNOWN"


df["original_diagnosis"] = df.apply(
    get_original_diagnosis,
    axis=1
)


# ------------------------------------------------------------
# BINARY LABEL
# ------------------------------------------------------------
# MEL = 1
# All other diagnoses = 0
# ------------------------------------------------------------

df["binary_label"] = (
    df["original_diagnosis"] == "MEL"
).astype(int)


# ------------------------------------------------------------
# HUMAN-READABLE LABEL
# ------------------------------------------------------------

df["binary_class"] = df["binary_label"].map({
    1: "Melanoma",
    0: "Non-melanoma"
})


# ------------------------------------------------------------
# DATA SOURCE
# ------------------------------------------------------------

df["dataset"] = "ISIC2018"


# ------------------------------------------------------------
# FINAL COLUMN ORDER
# ------------------------------------------------------------

output_columns = [
    "image",

    # Original diagnostic labels
    "MEL",
    "NV",
    "BCC",
    "AKIEC",
    "BKL",
    "DF",
    "VASC",

    # Harmonized labels
    "original_diagnosis",
    "binary_label",
    "binary_class",

    # Dataset information
    "dataset"
]

df = df[output_columns]


# ------------------------------------------------------------
# VALIDATION
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("LABEL VALIDATION")
print("=" * 60)

print("\nOriginal diagnosis distribution:")
print(
    df["original_diagnosis"]
    .value_counts()
    .to_string()
)

print("\nBinary label distribution:")

binary_counts = df["binary_class"].value_counts()

print(binary_counts.to_string())


# ------------------------------------------------------------
# CHECK MELANOMA COUNT
# ------------------------------------------------------------

mel_count = (
    df["binary_label"] == 1
).sum()

non_mel_count = (
    df["binary_label"] == 0
).sum()

print("\nMelanoma images     :", mel_count)
print("Non-melanoma images :", non_mel_count)


# ------------------------------------------------------------
# CHECK UNKNOWN LABELS
# ------------------------------------------------------------

unknown_count = (
    df["original_diagnosis"] == "UNKNOWN"
).sum()

print("\nUnknown diagnoses   :", unknown_count)


# ------------------------------------------------------------
# CHECK DUPLICATE IMAGE IDs
# ------------------------------------------------------------

duplicate_ids = df["image"].duplicated().sum()

print("Duplicate image IDs :", duplicate_ids)


# ------------------------------------------------------------
# SAVE
# ------------------------------------------------------------

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

df.to_csv(
    OUTPUT_FILE,
    index=False
)


# ------------------------------------------------------------
# SHOW SAMPLE
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("FIRST 10 HARMONIZED RECORDS")
print("=" * 60)

print(
    df[
        [
            "image",
            "original_diagnosis",
            "binary_label",
            "binary_class"
        ]
    ]
    .head(10)
    .to_string(index=False)
)


# ------------------------------------------------------------
# FINAL RESULT
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("LABEL HARMONIZATION RESULT")
print("=" * 60)

print("Total records :", len(df))
print("Melanoma      :", mel_count)
print("Non-melanoma  :", non_mel_count)
print("Unknown       :", unknown_count)

print("\nOutput saved to:")
print(OUTPUT_FILE)

print("\nDone.")