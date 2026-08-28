from pathlib import Path
import cv2
import numpy as np


# ============================================================
# ISIC 2018 - COLOR / ILLUMINATION NORMALIZATION
# LAB NORMALIZATION + CLAHE
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

INPUT_DIR = ROOT / "data" / "processed" / "ISIC2018" / "hair_removed"
OUTPUT_DIR = ROOT / "data" / "processed" / "ISIC2018" / "normalized"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_SIZE = (224, 224)

print("=" * 60)
print("ISIC 2018 - COLOR / ILLUMINATION NORMALIZATION")
print("=" * 60)

images = sorted(INPUT_DIR.glob("*.jpg"))

print()
print(f"Hair-removed images available: {len(images)}")
print(f"Target size                 : {IMAGE_SIZE}")
print()

processed = 0
already_existed = 0
failed = 0


def normalize_image(image):
    """
    LAB-based illumination normalization followed by CLAHE.

    Steps:
    RGB/BGR
      -> LAB
      -> illumination normalization
      -> CLAHE on L channel
      -> LAB -> BGR
    """

    # Convert BGR -> LAB
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)

    l_channel, a_channel, b_channel = cv2.split(lab)

    # --------------------------------------------------------
    # Illumination normalization
    # --------------------------------------------------------
    # Estimate smooth illumination using Gaussian blur
    illumination = cv2.GaussianBlur(
        l_channel,
        (0, 0),
        sigmaX=25
    )

    illumination = illumination.astype(np.float32)

    l_float = l_channel.astype(np.float32)

    # Normalize illumination while preserving local structure
    normalized_l = (
        l_float / (illumination + 1.0)
    ) * 128.0

    normalized_l = np.clip(
        normalized_l,
        0,
        255
    ).astype(np.uint8)

    # --------------------------------------------------------
    # CLAHE
    # --------------------------------------------------------
    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    enhanced_l = clahe.apply(normalized_l)

    # Reconstruct LAB image
    normalized_lab = cv2.merge(
        [enhanced_l, a_channel, b_channel]
    )

    # LAB -> BGR
    result = cv2.cvtColor(
        normalized_lab,
        cv2.COLOR_LAB2BGR
    )

    return result


for i, image_path in enumerate(images, start=1):

    output_path = OUTPUT_DIR / image_path.name

    if output_path.exists():
        already_existed += 1
        continue

    try:

        image = cv2.imread(
            str(image_path),
            cv2.IMREAD_COLOR
        )

        if image is None:
            raise ValueError("Unable to read image")

        # Ensure consistent spatial size
        image = cv2.resize(
            image,
            IMAGE_SIZE,
            interpolation=cv2.INTER_AREA
        )

        normalized = normalize_image(image)

        success = cv2.imwrite(
            str(output_path),
            normalized,
            [cv2.IMWRITE_JPEG_QUALITY, 95]
        )

        if not success:
            raise ValueError("Failed to save image")

        processed += 1

        if i % 500 == 0 or i == len(images):
            print(f"Processed: {i}/{len(images)}")

    except Exception as e:

        failed += 1
        print(
            f"Failed: {image_path.name} -> {e}"
        )


print()
print("=" * 60)
print("COLOR / ILLUMINATION NORMALIZATION RESULT")
print("=" * 60)

print(f"Newly processed : {processed}")
print(f"Already existed : {already_existed}")
print(f"Failed          : {failed}")

print()
print(f"Output images   : {len(list(OUTPUT_DIR.glob('*.jpg')))}")

print()
print("Output location:")
print(OUTPUT_DIR)

print()
print("Done.")