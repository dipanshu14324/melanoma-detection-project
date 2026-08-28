from pathlib import Path
import shutil


PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Extracted Task 3 folder
TASK3_DIR = (
    PROJECT_ROOT
    / "downloads"
    / "ISIC2018"
    / "extracted"
    / "task3"
)

# Final locations
IMAGE_DEST = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "ISIC2018"
    / "images"
)

METADATA_DEST = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "ISIC2018"
    / "metadata"
)


IMAGE_DEST.mkdir(parents=True, exist_ok=True)
METADATA_DEST.mkdir(parents=True, exist_ok=True)


print("=" * 60)
print("ISIC 2018 - ORGANIZING TASK 3")
print("=" * 60)


# ---------------------------------------------------------
# 1. Find all JPG images
# ---------------------------------------------------------

image_files = list(TASK3_DIR.rglob("*.jpg"))

print(f"\nTask 3 images found: {len(image_files)}")


# ---------------------------------------------------------
# 2. Copy images
# ---------------------------------------------------------

copied = 0
already_exists = 0

for image in image_files:

    destination = IMAGE_DEST / image.name

    if destination.exists():
        already_exists += 1
    else:
        shutil.copy2(image, destination)
        copied += 1


print(f"New images copied   : {copied}")
print(f"Already existed     : {already_exists}")


# ---------------------------------------------------------
# 3. Find CSV files
# ---------------------------------------------------------

csv_files = list(TASK3_DIR.rglob("*.csv"))

print(f"\nCSV files found: {len(csv_files)}")

for csv_file in csv_files:
    print(f"  {csv_file}")


# ---------------------------------------------------------
# 4. Copy CSV
# ---------------------------------------------------------

if len(csv_files) == 0:

    print("\nWARNING: No CSV file found.")

elif len(csv_files) == 1:

    csv_file = csv_files[0]

    destination = (
        METADATA_DEST
        / csv_file.name
    )

    shutil.copy2(
        csv_file,
        destination
    )

    print(
        f"\nGround-truth CSV copied to:\n"
        f"{destination}"
    )

else:

    print(
        "\nMultiple CSV files found."
        "\nWe will NOT copy automatically."
    )


# ---------------------------------------------------------
# 5. Final count
# ---------------------------------------------------------

final_images = list(
    IMAGE_DEST.glob("*.jpg")
)

print("\n" + "=" * 60)
print("FINAL RESULT")
print("=" * 60)

print(
    f"Total ISIC images in final folder: "
    f"{len(final_images)}"
)

print(
    f"\nImages location:\n"
    f"{IMAGE_DEST}"
)

print(
    f"\nMetadata location:\n"
    f"{METADATA_DEST}"
)

print("\nDone.")