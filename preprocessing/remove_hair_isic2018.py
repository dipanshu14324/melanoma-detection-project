from pathlib import Path
import cv2
import numpy as np

print("=" * 60)
print("ISIC 2018 - HAIR / ARTIFACT REMOVAL")
print("=" * 60)

# ---------------------------------------------------------
# PATHS
# ---------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

INPUT_DIR = (
    ROOT
    / "data"
    / "processed"
    / "ISIC2018"
    / "images"
)

OUTPUT_DIR = (
    ROOT
    / "data"
    / "processed"
    / "ISIC2018"
    / "hair_removed"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------
# GET IMAGES
# ---------------------------------------------------------

images = sorted(INPUT_DIR.glob("*.jpg"))

print(f"\nStandardized images available: {len(images)}")

if len(images) == 0:
    raise RuntimeError("No standardized images found.")

# ---------------------------------------------------------
# HAIR REMOVAL FUNCTION
# ---------------------------------------------------------

def remove_hair(image):

    # Convert to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Blackhat morphological operation
    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (9, 9)
    )

    blackhat = cv2.morphologyEx(
        gray,
        cv2.MORPH_BLACKHAT,
        kernel
    )

    # Threshold dark structures
    _, hair_mask = cv2.threshold(
        blackhat,
        10,
        255,
        cv2.THRESH_BINARY
    )

    # Slight dilation to cover complete hair
    kernel_dilate = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (3, 3)
    )

    hair_mask = cv2.dilate(
        hair_mask,
        kernel_dilate,
        iterations=1
    )

    # Inpainting
    result = cv2.inpaint(
        image,
        hair_mask,
        3,
        cv2.INPAINT_TELEA
    )

    return result


# ---------------------------------------------------------
# PROCESS
# ---------------------------------------------------------

processed = 0
skipped = 0
failed = 0

total = len(images)

for index, image_path in enumerate(images, start=1):

    output_path = OUTPUT_DIR / image_path.name

    # Don't process existing images again
    if output_path.exists():
        skipped += 1
        continue

    try:

        image = cv2.imread(
            str(image_path),
            cv2.IMREAD_COLOR
        )

        if image is None:
            raise ValueError("Unable to read image")

        # Hair / artifact removal
        result = remove_hair(image)

        # Save
        success = cv2.imwrite(
            str(output_path),
            result,
            [
                cv2.IMWRITE_JPEG_QUALITY,
                95
            ]
        )

        if not success:
            raise RuntimeError("Failed to save image")

        processed += 1

    except Exception as e:

        failed += 1

        print(
            f"\nFAILED: {image_path.name} -> {e}"
        )

    # Progress
    if index % 500 == 0 or index == total:

        print(
            f"Processed: {index}/{total}"
        )


# ---------------------------------------------------------
# RESULT
# ---------------------------------------------------------

print("\n" + "=" * 60)
print("HAIR / ARTIFACT REMOVAL RESULT")
print("=" * 60)

print(f"Newly processed : {processed}")
print(f"Already existed : {skipped}")
print(f"Failed          : {failed}")

final_count = len(
    list(OUTPUT_DIR.glob("*.jpg"))
)

print(f"\nOutput images   : {final_count}")

print("\nOutput location:")
print(OUTPUT_DIR)

print("\nDone.")