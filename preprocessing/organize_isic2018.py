from pathlib import Path
import shutil


# Project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Extracted ISIC data
EXTRACTED = PROJECT_ROOT / "downloads" / "ISIC2018" / "extracted" / "task1"

# Final destinations
IMAGE_DEST = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "ISIC2018"
    / "images"
)

MASK_DEST = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "ISIC2018"
    / "masks"
)


# Create destination folders
IMAGE_DEST.mkdir(parents=True, exist_ok=True)
MASK_DEST.mkdir(parents=True, exist_ok=True)


print("=" * 60)
print("ISIC 2018 - ORGANIZING TASK 1")
print("=" * 60)


# ---------------------------------------------------------
# 1. Find and copy images
# ---------------------------------------------------------

image_files = list(EXTRACTED.rglob("*.jpg"))

print(f"\nImages found: {len(image_files)}")

for image in image_files:

    destination = IMAGE_DEST / image.name

    if not destination.exists():
        shutil.copy2(image, destination)


# ---------------------------------------------------------
# 2. Find and copy segmentation masks
# ---------------------------------------------------------

mask_files = list(
    EXTRACTED.rglob("*_segmentation.png")
)

print(f"Masks found: {len(mask_files)}")

for mask in mask_files:

    destination = MASK_DEST / mask.name

    if not destination.exists():
        shutil.copy2(mask, destination)


# ---------------------------------------------------------
# 3. Final verification
# ---------------------------------------------------------

final_images = list(IMAGE_DEST.glob("*.jpg"))
final_masks = list(
    MASK_DEST.glob("*_segmentation.png")
)

print("\n" + "=" * 60)
print("FINAL RESULT")
print("=" * 60)

print(f"Images copied : {len(final_images)}")
print(f"Masks copied  : {len(final_masks)}")

print("\nImages location:")
print(IMAGE_DEST)

print("\nMasks location:")
print(MASK_DEST)

print("\nDone.")