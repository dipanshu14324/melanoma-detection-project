from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent

IMAGE_DIR = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "ISIC2018"
    / "images"
)

MASK_DIR = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "ISIC2018"
    / "masks"
)


# ---------------------------------------------------------
# Get image IDs
# ---------------------------------------------------------

image_ids = {
    image.stem
    for image in IMAGE_DIR.glob("*.jpg")
}


# ---------------------------------------------------------
# Get mask IDs
# ---------------------------------------------------------

mask_ids = {
    mask.stem.replace("_segmentation", "")
    for mask in MASK_DIR.glob("*_segmentation.png")
}


# ---------------------------------------------------------
# Compare
# ---------------------------------------------------------

images_without_masks = image_ids - mask_ids
masks_without_images = mask_ids - image_ids

matched_pairs = image_ids & mask_ids


# ---------------------------------------------------------
# Print results
# ---------------------------------------------------------

print("=" * 60)
print("ISIC 2018 IMAGE-MASK VERIFICATION")
print("=" * 60)

print(f"\nTotal images          : {len(image_ids)}")
print(f"Total masks           : {len(mask_ids)}")
print(f"Matched image/masks   : {len(matched_pairs)}")
print(f"Images without masks  : {len(images_without_masks)}")
print(f"Masks without images  : {len(masks_without_images)}")


# ---------------------------------------------------------
# Show problems if any
# ---------------------------------------------------------

if images_without_masks:

    print("\nImages without masks:")

    for image_id in sorted(images_without_masks)[:20]:
        print(image_id)


if masks_without_images:

    print("\nMasks without images:")

    for mask_id in sorted(masks_without_images)[:20]:
        print(mask_id)


# ---------------------------------------------------------
# Final status
# ---------------------------------------------------------

if (
    len(images_without_masks) == 0
    and len(masks_without_images) == 0
):

    print("\n" + "=" * 60)
    print("SUCCESS: Every image has a corresponding mask.")
    print("=" * 60)

else:

    print("\n" + "=" * 60)
    print("WARNING: Some image/mask pairs do not match.")
    print("=" * 60)