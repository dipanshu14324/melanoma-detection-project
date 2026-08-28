from pathlib import Path
import cv2
import numpy as np


# ============================================================
# ISIC 2018 - AUTOMATIC LESION SEGMENTATION + MASK REFINEMENT
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

IMAGE_DIR = ROOT / "data" / "processed" / "ISIC2018" / "normalized"
OUTPUT_MASK_DIR = ROOT / "data" / "processed" / "ISIC2018" / "masks"

OUTPUT_MASK_DIR.mkdir(parents=True, exist_ok=True)

TARGET_SIZE = (224, 224)


print("=" * 60)
print("ISIC 2018 - AUTOMATIC LESION SEGMENTATION")
print("=" * 60)

images = sorted(IMAGE_DIR.glob("*.jpg"))

print()
print(f"Normalized images available : {len(images)}")
print(f"Target mask size            : {TARGET_SIZE}")
print()


def create_lesion_mask(image):
    """
    Automatic lesion segmentation.

    Steps:
    1. Convert RGB/BGR image to grayscale
    2. Blur image to reduce noise
    3. Estimate lesion region using adaptive thresholding
    4. Morphological opening
    5. Morphological closing
    6. Remove small components
    7. Keep the largest meaningful lesion component
    8. Fill holes
    """

    # --------------------------------------------------------
    # Resize
    # --------------------------------------------------------

    image = cv2.resize(
        image,
        TARGET_SIZE,
        interpolation=cv2.INTER_AREA
    )

    # --------------------------------------------------------
    # Grayscale
    # --------------------------------------------------------

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    # --------------------------------------------------------
    # Gaussian smoothing
    # --------------------------------------------------------

    blurred = cv2.GaussianBlur(
        gray,
        (7, 7),
        0
    )

    # --------------------------------------------------------
    # Adaptive threshold
    # --------------------------------------------------------

    mask = cv2.adaptiveThreshold(
        blurred,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        31,
        5
    )

    # --------------------------------------------------------
    # Morphological cleanup
    # --------------------------------------------------------

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (5, 5)
    )

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        kernel
    )

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        kernel
    )

    # --------------------------------------------------------
    # Connected components
    # --------------------------------------------------------

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask,
        connectivity=8
    )

    if num_labels <= 1:
        return mask

    image_area = mask.shape[0] * mask.shape[1]

    candidates = []

    for label in range(1, num_labels):

        area = stats[label, cv2.CC_STAT_AREA]

        # Ignore extremely small components
        if area < image_area * 0.01:
            continue

        # Ignore almost entire image
        if area > image_area * 0.90:
            continue

        candidates.append(
            (label, area)
        )

    # --------------------------------------------------------
    # Select largest meaningful component
    # --------------------------------------------------------

    if candidates:

        largest_label = max(
            candidates,
            key=lambda x: x[1]
        )[0]

        refined = np.zeros_like(mask)

        refined[
            labels == largest_label
        ] = 255

        mask = refined

    # --------------------------------------------------------
    # Hole filling
    # --------------------------------------------------------

    flood = mask.copy()

    h, w = mask.shape

    flood_mask = np.zeros(
        (h + 2, w + 2),
        np.uint8
    )

    cv2.floodFill(
        flood,
        flood_mask,
        (0, 0),
        255
    )

    flood_inverse = cv2.bitwise_not(
        flood
    )

    mask = mask | flood_inverse

    # --------------------------------------------------------
    # Final morphological refinement
    # --------------------------------------------------------

    kernel_small = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (3, 3)
    )

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        kernel_small
    )

    return mask


processed = 0
already_exists = 0
failed = 0


# ============================================================
# PROCESS ALL CLASSIFICATION IMAGES
# ============================================================

for i, image_path in enumerate(images, start=1):

    image_id = image_path.stem

    output_path = (
        OUTPUT_MASK_DIR /
        f"{image_id}.png"
    )

    # --------------------------------------------------------
    # Skip existing mask
    # --------------------------------------------------------

    if output_path.exists():

        already_exists += 1

        continue

    try:

        image = cv2.imread(
            str(image_path),
            cv2.IMREAD_COLOR
        )

        if image is None:

            raise ValueError(
                "Unable to read image"
            )

        # ----------------------------------------------------
        # Create automatic lesion mask
        # ----------------------------------------------------

        mask = create_lesion_mask(
            image
        )

        # ----------------------------------------------------
        # Save mask
        # ----------------------------------------------------

        success = cv2.imwrite(
            str(output_path),
            mask
        )

        if not success:

            raise ValueError(
                "Failed to save mask"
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
print("AUTOMATIC SEGMENTATION RESULT")
print("=" * 60)

print(
    f"Newly processed : {processed}"
)

print(
    f"Already existed : {already_exists}"
)

print(
    f"Failed          : {failed}"
)

print()
print(
    f"Output masks    : "
    f"{processed + already_exists}"
)

print()
print("Output location:")
print(
    OUTPUT_MASK_DIR
)

print()
print("Done.")