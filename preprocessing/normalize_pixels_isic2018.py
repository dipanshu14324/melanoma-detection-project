from pathlib import Path
import cv2
import numpy as np


# ============================================================
# ISIC 2018 - PIXEL / IMAGENET NORMALIZATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

ROI_DIR = ROOT / "data" / "processed" / "ISIC2018" / "roi"
OUTPUT_DIR = ROOT / "data" / "processed" / "ISIC2018" / "model_ready"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET_SIZE = (224, 224)

# ImageNet normalization
MEAN = np.array(
    [0.485, 0.456, 0.406],
    dtype=np.float32
)

STD = np.array(
    [0.229, 0.224, 0.225],
    dtype=np.float32
)


print("=" * 60)
print("ISIC 2018 - PIXEL / IMAGENET NORMALIZATION")
print("=" * 60)

images = sorted(ROI_DIR.glob("*.jpg"))

print()
print(f"ROI images available : {len(images)}")
print(f"Target size          : {TARGET_SIZE}")
print(f"Normalization        : ImageNet")
print(f"Mean                 : {MEAN.tolist()}")
print(f"Std                  : {STD.tolist()}")
print()


processed = 0
already_exists = 0
failed = 0


# ============================================================
# PROCESS ROI IMAGES
# ============================================================

for i, image_path in enumerate(images, start=1):

    image_id = image_path.stem

    output_path = (
        OUTPUT_DIR /
        f"{image_id}.npy"
    )

    # --------------------------------------------------------
    # Skip existing files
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
                "Unable to read ROI image"
            )

        # ----------------------------------------------------
        # OpenCV BGR -> RGB
        # ----------------------------------------------------

        image = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        # ----------------------------------------------------
        # Ensure 224 x 224
        # ----------------------------------------------------

        image = cv2.resize(
            image,
            TARGET_SIZE,
            interpolation=cv2.INTER_AREA
        )

        # ----------------------------------------------------
        # Convert uint8 -> float32
        # ----------------------------------------------------

        image = image.astype(
            np.float32
        )

        # ----------------------------------------------------
        # Pixel normalization [0,255] -> [0,1]
        # ----------------------------------------------------

        image = image / 255.0

        # ----------------------------------------------------
        # ImageNet normalization
        # ----------------------------------------------------

        image = (
            image - MEAN
        ) / STD

        # ----------------------------------------------------
        # Save model-ready array
        # ----------------------------------------------------

        np.save(
            output_path,
            image.astype(np.float32)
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
print("PIXEL / IMAGENET NORMALIZATION RESULT")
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
    f"Total model-ready arrays: "
    f"{processed + already_exists}"
)

print()
print("Output location:")
print(
    OUTPUT_DIR
)

print()
print("Done.")