from pathlib import Path
import cv2
import numpy as np
import pandas as pd


# ============================================================
# HAM10000 - CREATE MODEL-READY DATASET
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

IMAGE_DIR = (
    ROOT
    / "data"
    / "raw"
    / "HAM10000"
    / "images"
)

METADATA_FILE = (
    ROOT
    / "data"
    / "raw"
    / "HAM10000"
    / "metadata"
    / "HAM10000_metadata.csv"
)

OUTPUT_DIR = (
    ROOT
    / "data"
    / "processed"
    / "HAM10000"
    / "model_ready"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

TARGET_SIZE = (224, 224)


# ============================================================
# IMAGENET NORMALIZATION
# ============================================================

MEAN = np.array(
    [0.485, 0.456, 0.406],
    dtype=np.float32
)

STD = np.array(
    [0.229, 0.224, 0.225],
    dtype=np.float32
)


# ============================================================
# START
# ============================================================

print("=" * 70)
print("HAM10000 - MODEL-READY DATA PREPARATION")
print("=" * 70)


# ============================================================
# LOAD METADATA
# ============================================================

print()
print("LOADING METADATA")
print("-" * 70)

df = pd.read_csv(METADATA_FILE)

print(
    f"Metadata rows: {len(df)}"
)


# ============================================================
# VERIFY IMAGE FILES
# ============================================================

print()
print("VERIFYING IMAGE FILES")
print("-" * 70)

image_ids = (
    df["image_id"]
    .astype(str)
    .tolist()
)

missing = []

for image_id in image_ids:

    image_path = (
        IMAGE_DIR
        / f"{image_id}.jpg"
    )

    if not image_path.exists():

        missing.append(image_id)


print(
    f"Images expected : {len(image_ids)}"
)

print(
    f"Images missing  : {len(missing)}"
)

if missing:

    print()
    print("First missing images:")

    for image_id in missing[:20]:

        print(image_id)

    raise FileNotFoundError(
        "Some HAM10000 images are missing."
    )


# ============================================================
# PROCESS IMAGES
# ============================================================

print()
print("PROCESSING IMAGES")
print("-" * 70)

processed = 0
already_exists = 0
failed = 0


for index, image_id in enumerate(
    image_ids,
    start=1
):

    input_path = (
        IMAGE_DIR
        / f"{image_id}.jpg"
    )

    output_path = (
        OUTPUT_DIR
        / f"{image_id}.npy"
    )


    # --------------------------------------------------------
    # Skip existing file
    # --------------------------------------------------------

    if output_path.exists():

        already_exists += 1

        continue


    try:

        # ----------------------------------------------------
        # Read image
        # ----------------------------------------------------

        image = cv2.imread(
            str(input_path)
        )

        if image is None:

            raise ValueError(
                "OpenCV could not read image."
            )


        # ----------------------------------------------------
        # BGR -> RGB
        # ----------------------------------------------------

        image = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )


        # ----------------------------------------------------
        # Resize
        # ----------------------------------------------------

        image = cv2.resize(
            image,
            TARGET_SIZE,
            interpolation=cv2.INTER_AREA
        )


        # ----------------------------------------------------
        # Convert uint8 -> float32 [0,1]
        # ----------------------------------------------------

        image = (
            image.astype(
                np.float32
            ) / 255.0
        )


        # ----------------------------------------------------
        # ImageNet normalization
        # ----------------------------------------------------

        image = (
            image - MEAN
        ) / STD


        # ----------------------------------------------------
        # Verify format
        # ----------------------------------------------------

        if image.shape != (
            224,
            224,
            3
        ):

            raise ValueError(
                f"Unexpected shape: {image.shape}"
            )


        if image.dtype != np.float32:

            image = image.astype(
                np.float32
            )


        # ----------------------------------------------------
        # Save
        # ----------------------------------------------------

        np.save(
            output_path,
            image
        )

        processed += 1


    except Exception as e:

        failed += 1

        print(
            f"FAILED: {image_id} -> {e}"
        )


    # --------------------------------------------------------
    # Progress
    # --------------------------------------------------------

    if (
        index % 500 == 0
        or index == len(image_ids)
    ):

        print(
            f"Processed: "
            f"{index}/{len(image_ids)}"
        )


# ============================================================
# SUMMARY
# ============================================================

print()
print("=" * 70)
print("HAM10000 MODEL-READY PREPARATION COMPLETE")
print("=" * 70)

print()
print(
    f"Total images       : {len(image_ids)}"
)

print(
    f"Newly processed    : {processed}"
)

print(
    f"Already existed    : {already_exists}"
)

print(
    f"Failed             : {failed}"
)

print()
print(
    "Expected array shape: (224, 224, 3)"
)

print(
    "Expected dtype      : float32"
)

print()
print(
    f"Output directory:"
)

print(
    OUTPUT_DIR
)

print()
print("Done.")