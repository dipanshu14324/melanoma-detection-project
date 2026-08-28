from pathlib import Path
from PIL import Image
import imagehash
import pandas as pd

# ============================================================
# ISIC 2018 - PERCEPTUAL DUPLICATE DETECTION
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

REPORT_FILE = (
    REPORT_DIR
    / "perceptual_duplicates_isic2018.csv"
)

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png"}

# Smaller = stricter similarity
HASH_DISTANCE_THRESHOLD = 5


print("=" * 60)
print("ISIC 2018 - PERCEPTUAL DUPLICATE DETECTION")
print("=" * 60)

image_files = sorted(
    [
        p for p in IMAGE_DIR.iterdir()
        if p.is_file()
        and p.suffix.lower() in VALID_EXTENSIONS
    ]
)

print(f"\nImages to analyze: {len(image_files)}")
print(f"Hash distance threshold: {HASH_DISTANCE_THRESHOLD}")


# ------------------------------------------------------------
# CREATE PERCEPTUAL HASHES
# ------------------------------------------------------------

hashes = []

failed = 0

for index, image_path in enumerate(image_files, start=1):

    try:

        with Image.open(image_path) as img:

            # Convert consistently
            img = img.convert("RGB")

            # Perceptual hash
            phash = imagehash.phash(img)

            hashes.append(
                (
                    image_path.name,
                    phash
                )
            )

    except Exception as e:

        failed += 1

        print(
            f"FAILED: {image_path.name} -> {e}"
        )

    if index % 1000 == 0:

        print(
            f"Hashed: {index}/{len(image_files)}"
        )


# ------------------------------------------------------------
# FIND PERCEPTUAL DUPLICATE CANDIDATES
# ------------------------------------------------------------

print("\nSearching for perceptual matches...")

duplicate_groups = []

visited = set()

for i in range(len(hashes)):

    if i in visited:
        continue

    name_a, hash_a = hashes[i]

    group = [name_a]

    group_indices = [i]

    for j in range(i + 1, len(hashes)):

        if j in visited:
            continue

        name_b, hash_b = hashes[j]

        distance = hash_a - hash_b

        if distance <= HASH_DISTANCE_THRESHOLD:

            group.append(name_b)
            group_indices.append(j)

    if len(group) > 1:

        for idx in group_indices:
            visited.add(idx)

        duplicate_groups.append(
            {
                "group_id": len(duplicate_groups) + 1,
                "count": len(group),
                "images": " | ".join(group)
            }
        )


# ------------------------------------------------------------
# SAVE REPORT
# ------------------------------------------------------------

duplicates_df = pd.DataFrame(
    duplicate_groups,
    columns=[
        "group_id",
        "count",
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

images_in_groups = sum(
    group["count"]
    for group in duplicate_groups
)

print("\n" + "=" * 60)
print("PERCEPTUAL DUPLICATE SUMMARY")
print("=" * 60)

print(f"Images analyzed          : {len(hashes)}")
print(f"Failed images            : {failed}")
print(f"Duplicate groups         : {len(duplicate_groups)}")
print(f"Images in candidate groups: {images_in_groups}")

if duplicate_groups:

    print("\nCandidate groups:")

    for group in duplicate_groups:

        print(
            f"\nGroup {group['group_id']}"
        )

        print(
            f"Count: {group['count']}"
        )

        print(
            f"Images: {group['images']}"
        )

else:

    print(
        "\nNo perceptual duplicate candidates found."
    )


print("\nReport saved to:")
print(REPORT_FILE)

print("\nDone.")
