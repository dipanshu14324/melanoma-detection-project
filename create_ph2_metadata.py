import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent

xlsx = ROOT / "data" / "raw" / "PH2" / "PH2Dataset" / "PH2_dataset.xlsx"
out_dir = ROOT / "data" / "processed" / "PH2" / "metadata"
out_dir.mkdir(parents=True, exist_ok=True)

raw = pd.read_excel(
    xlsx,
    sheet_name="Folha1",
    header=None
)

df = raw.iloc[13:].copy()

df.columns = [
    "image",
    "histological_diagnosis",
    "common_nevus",
    "atypical_nevus",
    "melanoma",
    "asymmetry",
    "pigment_network",
    "dots_globules",
    "streaks",
    "regression_areas",
    "blue_whitish_veil",
    "white",
    "red",
    "light_brown",
    "dark_brown",
    "blue_gray",
    "black"
]

df = df[df["image"].notna()].copy()

df["image"] = df["image"].astype(str).str.strip()

# Melanoma = positive class
df["binary_label"] = (
    df["melanoma"]
    .astype(str)
    .str.strip()
    .eq("X")
    .astype(int)
)

df["binary_class"] = df["binary_label"].map({
    0: "non_melanoma",
    1: "melanoma"
})

df["dataset"] = "PH2"

df = df[
    [
        "image",
        "binary_label",
        "binary_class",
        "dataset",
        "histological_diagnosis",
        "common_nevus",
        "atypical_nevus",
        "melanoma"
    ]
]

output = out_dir / "ph2_metadata.csv"

df.to_csv(
    output,
    index=False
)

print("=" * 70)
print("PH2 METADATA CREATED")
print("=" * 70)
print()
print("Total images:", len(df))
print()
print("Class distribution:")
print(df["binary_class"].value_counts())
print()
print("Binary labels:")
print(df["binary_label"].value_counts().sort_index())
print()
print("Output:")
print(output)
print()
print(df.head(10).to_string(index=False))
