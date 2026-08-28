from pathlib import Path
import cv2
import numpy as np


# ============================================================
# ISIC 2018 - LESION ROI EXTRACTION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

IMAGE_DIR = ROOT / "data" / "processed" / "ISIC2018" / "normalized"
MASK_DIR = ROOT / "data" / "processed" / "ISIC2018" / "masks"
OUTPUT_DIR = ROOT / "data" / "processed" / "ISIC2018" / "roi"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET_SIZE = (224, 224)

# Context around lesion
PADDING_RATIO = 0.15


print("=" * 60)
print("ISIC 2018 - LESION ROI EXTRACTION")
print("=" * 60)

images = sorted(IMAGE_DIR.glob("*.jpg"))

print()
print(f"Normalized images available : {len(images)}")
print(f"Target ROI size             : {TARGET_SIZE}")
print(f"Context padding             : {PADDING_RATIO * 100:.0f}%")
print()


def extract_roi(image, mask):
    """
    Extract lesion-focused ROI using the segmentation mask.

    Steps:
    1. Find lesion pixels
    2. Calculate bounding box
    3. Add contextual padding
    4. Keep bounding box inside image
    5. Crop lesion ROI
    6. Resize to 224x224
    """

    # --------------------------------------------------------
    # Make sure mask is binary
    # --------------------------------------------------------

    _, binary_mask = cv2.threshold(
        mask,
        127,
        255,
        cv2.THRESH_BINARY
    )

    # --------------------------------------------------------
    # Find lesion coordinates
    # --------------------------------------------------------

    coordinates = cv2.findNonZero(
        binary_mask
    )

    # --------------------------------------------------------
    # If no lesion found, use complete image
    # --------------------------------------------------------

    if coordinates is None:

        roi = image

    else:

        x, y, w, h = cv2.boundingRect(
            coordinates
        )

        image_h, image_w = image.shape[:2]

        # ----------------------------------------------------
        # Add contextual padding
        # ----------------------------------------------------

        pad_x = int(w * PADDING_RATIO)
        pad_y = int(h * PADDING_RATIO)

        x1 = max(
            0,
            x - pad_x
        )

        y1 = max(
            0,
            y - pad_y
        )

        x2 = min(
            image_w,
            x + w + pad_x
        )

        y2 = min(
            image_h,
            y + h + pad_y
        )

        # ----------------------------------------------------
        # Crop ROI
        # ----------------------------------------------------

        roi = image[
            y1:y2,
            x1:x2
        ]

    # --------------------------------------------------------
    # Resize to common model input
    # --------------------------------------------------------

    roi = cv2.resize(
        roi,
        TARGET_SIZE,
        interpolation=cv2.INTER_AREA
    )

    return roi


processed = 0
already_exists = 0
missing_mask = 0
failed = 0


# ============================================================
# PROCESS IMAGES
# ============================================================

for i, image_path in enumerate(
    images,
    start=1
):

    image_id = image_path.stem

    output_path = (
        OUTPUT_DIR /
        f"{image_id}.jpg"
    )

    # --------------------------------------------------------
    # Skip existing ROI
    # --------------------------------------------------------

    if output_path.exists():

        already_exists += 1

        continue

    try:

        # ----------------------------------------------------
        # Read image
        # ----------------------------------------------------

        image = cv2.imread(
            str(image_path),
            cv2.IMREAD_COLOR
        )

        if image is None:

            raise ValueError(
                "Unable to read image"
            )

        # ----------------------------------------------------
        # Find corresponding mask
        # ----------------------------------------------------

        mask_path = (
            MASK_DIR /
            f"{image_id}.png"
        )

        if not mask_path.exists():

            missing_mask += 1

            continue

        # ----------------------------------------------------
        # Read mask
        # ----------------------------------------------------

        mask = cv2.imread(
            str(mask_path),
            cv2.IMREAD_GRAYSCALE
        )

        if mask is None:

            raise ValueError(
                "Unable to read mask"
            )

        # ----------------------------------------------------
        # Extract ROI
        # ----------------------------------------------------

        roi = extract_roi(
            image,
            mask
        )

        # ----------------------------------------------------
        # Save ROI
        # ----------------------------------------------------

        success = cv2.imwrite(
            str(output_path),
            roi,
            [
                cv2.IMWRITE_JPEG_QUALITY,
                95
            ]
        )

        if not success:

            raise ValueError(
                "Failed to save ROI"
            )

        processed += 1

    except Exception as e:

        failed += 1

        print(
            f"Failed: {image_id} -> {e}"
        )

    # --------------------------------------------------------
    # Progress
    # --------------------------------------------------------

    if (
        i % 500 == 0
        or i == len(images)
    ):

        print(
            f"Processed: {i}/{len(images)}"
        )


# ============================================================
# RESULT
# ============================================================

print()
print("=" * 60)
print("LESION ROI EXTRACTION RESULT")
print("=" * 60)

print(
    f"Newly processed : {processed}"
)

print(
    f"Already existed : {already_exists}"
)

print(
    f"Missing masks   : {missing_mask}"
)

print(
    f"Failed          : {failed}"
)

print()
print(
    f"Total ROI images: "
    f"{processed + already_exists}"
)

print()
print("Output location:")
print(
    OUTPUT_DIR
)

print()
print("Done.")