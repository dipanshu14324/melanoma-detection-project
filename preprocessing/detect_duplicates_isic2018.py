from pathlib import Path
import hashlib
import pandas as pd

# ============================================================
# ISIC 2018 - EXACT DUPLICATE DETECTION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

IMAGE_DIR = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "ISIC2018"
    / "images"
)

REPORT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "ISIC2018"
    / "metadata"
)

REPORT_DIR.mkdir(parents=True, exist_ok=True)

REPORT_FILE = REPORT_DIR / "exact_duplicates_isic2018.csv"

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png"}


print("=" * 60)
print("ISIC 2018 - EXACT DUPLICATE DETECTION")
print("=" * 60)

image_files = sorted(
    [
        p for p in IMAGE_DIR.iterdir()
        if p.is_file()
        and p.suffix.lower() in VALID_EXTENSIONS
    ]
)

print(f"\nImages to check: {len(image_files)}")


# ------------------------------------------------------------
# SHA-256 HASH
# ------------------------------------------------------------

hash_groups = {}

for index, image_path in enumerate(image_files, start=1):

    sha256 = hashlib.sha256()

    try:

        with open(image_path, "rb") as f:

            while True:

                chunk = f.read(1024 * 1024)

                if not chunk:
                    break

                sha256.update(chunk)

        file_hash = sha256.hexdigest()

        hash_groups.setdefault(file_hash, []).append(
            image_path.name
        )

    except Exception as e:

        print(f"ERROR: {image_path.name} -> {e}")

    if index % 1000 == 0:

        print(f"Checked: {index}/{len(image_files)}")


# ------------------------------------------------------------
# FIND DUPLICATE GROUPS
# ------------------------------------------------------------

duplicate_groups = []

for file_hash, filenames in hash_groups.items():

    if len(filenames) > 1:

        duplicate_groups.append(
            {
                "sha256": file_hash,
                "duplicate_count": len(filenames),
                "images": " | ".join(filenames)
            }
        )


# ------------------------------------------------------------
# SAVE REPORT
# ------------------------------------------------------------

duplicates_df = pd.DataFrame(
    duplicate_groups,
    columns=[
        "sha256",
        "duplicate_count",
        "images"
    ]
)

duplicates_df.to_csv(
    REPORT_FILE,
    index=False
)


# ------------------------------------------------------------
# SUMMARY
# ------------------------------------------------------------

duplicate_image_count = sum(
    row["duplicate_count"]
    for row in duplicate_groups
)

print("\n" + "=" * 60)
print("EXACT DUPLICATE SUMMARY")
print("=" * 60)

print(f"Total images checked       : {len(image_files)}")
print(f"Unique file hashes         : {len(hash_groups)}")
print(f"Duplicate groups           : {len(duplicate_groups)}")
print(f"Images involved in groups  : {duplicate_image_count}")

if duplicate_groups:

    print("\nDuplicate groups found:")

    for group in duplicate_groups:

        print(
            f"\nHash: {group['sha256']}"
        )

        print(
            f"Count: {group['duplicate_count']}"
        )

        print(
            f"Images: {group['images']}"
        )

else:

    print("\nNo exact duplicates found.")

print("\nReport saved to:")
print(REPORT_FILE)

print("\nDone.")