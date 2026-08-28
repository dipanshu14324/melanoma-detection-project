from pathlib import Path
import pandas as pd


# =========================================================
# PATHS
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

TASK3_DIR = (
    PROJECT_ROOT
    / "downloads"
    / "ISIC2018"
    / "extracted"
    / "task3"
)

IMAGE_DIR = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "ISIC2018"
    / "images"
)


# =========================================================
# FIND GROUND TRUTH CSV
# =========================================================

csv_files = list(TASK3_DIR.rglob("*.csv"))

print("=" * 60)
print("ISIC 2018 TASK 3 DIAGNOSIS VERIFICATION")
print("=" * 60)

print(f"\nCSV files found: {len(csv_files)}")

for file in csv_files:
    print(f"  {file}")


# We specifically want Training GroundTruth,
# NOT LesionGroupings.
ground_truth_files = [
    file
    for file in csv_files
    if "GroundTruth" in file.name
    and "LesionGroupings" not in file.name
]


if len(ground_truth_files) == 0:
    print("\nERROR: Training Ground Truth CSV not found.")
    raise SystemExit


csv_path = ground_truth_files[0]

print("\nUsing:")
print(csv_path)


# =========================================================
# READ CSV
# =========================================================

df = pd.read_csv(csv_path)

print("\nCSV shape:")
print(df.shape)

print("\nCSV columns:")
for column in df.columns:
    print(" ", column)


print("\nFirst 5 rows:")
print(df.head())


# =========================================================
# FIND IMAGE ID COLUMN
# =========================================================

possible_id_columns = [
    "image",
    "image_id",
    "imageId",
    "ISIC_id",
    "isic_id"
]

id_column = None

for column in possible_id_columns:
    if column in df.columns:
        id_column = column
        break


if id_column is None:

    print("\nERROR: Could not identify image ID column.")

    print("\nAvailable columns:")
    print(list(df.columns))

    raise SystemExit


print(f"\nImage ID column: {id_column}")


# =========================================================
# GET TASK 3 IMAGE IDs
# =========================================================

# IMPORTANT:
# We identify Task 3 images by their ID range/prefix.
# Task 3 images in your extracted folder start with ISIC_0024...

task3_images = []

for image in IMAGE_DIR.glob("*.jpg"):

    # Task 3 images in this dataset are >= ISIC_0024306.
    # We use the CSV IDs later for exact matching.

    task3_images.append(image)


# =========================================================
# GET CSV IDs
# =========================================================

csv_ids = (
    df[id_column]
    .astype(str)
    .str.replace(".jpg", "", regex=False)
    .str.strip()
)

csv_ids = set(csv_ids)


# =========================================================
# MATCH CSV IDs AGAINST ALL IMAGE IDs
# =========================================================

all_image_ids = {
    image.stem
    for image in IMAGE_DIR.glob("*.jpg")
}

matched_ids = csv_ids & all_image_ids

csv_without_image = csv_ids - all_image_ids


# =========================================================
# RESULTS
# =========================================================

print("\n" + "=" * 60)
print("TASK 3 IMAGE ↔ LABEL VERIFICATION")
print("=" * 60)

print(f"\nGround-truth rows      : {len(df)}")
print(f"Unique CSV image IDs   : {len(csv_ids)}")
print(f"Total images available : {len(all_image_ids)}")
print(f"Matched Task 3 IDs     : {len(matched_ids)}")
print(f"CSV IDs without image  : {len(csv_without_image)}")


# =========================================================
# SHOW MISSING IDS
# =========================================================

if csv_without_image:

    print("\nFirst missing image IDs:")

    for image_id in sorted(csv_without_image)[:20]:
        print(" ", image_id)


# =========================================================
# DIAGNOSIS COLUMNS
# =========================================================

print("\n" + "=" * 60)
print("DIAGNOSIS LABEL INFORMATION")
print("=" * 60)

diagnosis_columns = [
    "MEL",
    "NV",
    "BCC",
    "AKIEC",
    "BKL",
    "DF",
    "VASC"
]

available_diagnosis_columns = [
    column
    for column in diagnosis_columns
    if column in df.columns
]

print("\nDiagnosis columns found:")

for column in available_diagnosis_columns:
    print(" ", column)


# =========================================================
# LABEL DISTRIBUTION
# =========================================================

if available_diagnosis_columns:

    print("\nDiagnosis counts:")

    for column in available_diagnosis_columns:

        count = int(df[column].sum())

        print(
            f"  {column:6s}: {count}"
        )


# =========================================================
# FINAL STATUS
# =========================================================

print("\n" + "=" * 60)

if (
    len(df) == 10015
    and len(csv_ids) == 10015
    and len(matched_ids) == 10015
    and len(csv_without_image) == 0
):

    print("SUCCESS: All 10,015 Task 3 labels match images.")

else:

    print("WARNING: Task 3 verification needs investigation.")

print("=" * 60)