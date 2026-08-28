from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import cv2


# ============================================================
# PH2 DATASET - PREPROCESSING
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = (
    ROOT
    / "data"
    / "raw"
    / "PH2"
    / "PH2Dataset"
    / "PH2 Dataset images"
)

SPLIT_FILE = (
    ROOT
    / "data"
    / "processed"
    / "PH2"
    / "metadata"
    / "dataset_split_ph2.csv"
)

OUTPUT_DIR = (
    ROOT
    / "data"
    / "processed"
    / "PH2"
    / "model_ready"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

IMG_SIZE = (224, 224)


# ============================================================
# START
# ============================================================

print("=" * 70)
print("PH2 DATASET - PREPROCESSING")
print("=" * 70)

print()
print("Raw directory:")
print(RAW_DIR)

print()
print("Output directory:")
print(OUTPUT_DIR)


# ============================================================
# LOAD SPLIT
# ============================================================

df = pd.read_csv(SPLIT_FILE)

print()
print("Total samples:", len(df))


# ============================================================
# IMAGE FINDER
# ============================================================

def find_image(image_id):

    image_path = (
        RAW_DIR
        / str(image_id)
        / f"{image_id}_Dermoscopic_Image"
        / f"{image_id}.bmp"
    )

    return image_path


# ============================================================
# PREPROCESS IMAGE
# ============================================================

def preprocess_image(image_path):

    # Read image
    image = cv2.imread(
        str(image_path)
    )

    if image is None:
        raise FileNotFoundError(
            f"Could not read image: {image_path}"
        )

    # BGR -> RGB
    image = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    # Resize
    image = cv2.resize(
        image,
        IMG_SIZE,
        interpolation=cv2.INTER_AREA
    )

    # --------------------------------------------------------
    # ILLUMINATION / COLOR NORMALIZATION
    # --------------------------------------------------------

    image_float = image.astype(
        np.float32
    ) / 255.0

    # --------------------------------------------------------
    # CLAHE
    # --------------------------------------------------------

    lab = cv2.cvtColor(
        image,
        cv2.COLOR_RGB2LAB
    )

    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    l = clahe.apply(l)

    lab = cv2.merge(
        [l, a, b]
    )

    image = cv2.cvtColor(
        lab,
        cv2.COLOR_LAB2RGB
    )

    # Normalize
    image = (
        image.astype(np.float32)
        / 255.0
    )

    return image


# ============================================================
# PROCESS
# ============================================================

success = 0
failed = 0

failed_images = []


print()
print("=" * 70)
print("PROCESSING IMAGES")
print("=" * 70)

for index, row in df.iterrows():

    image_id = str(
        row["image"]
    ).strip()

    source = find_image(
        image_id
    )

    output = (
        OUTPUT_DIR
        / f"{image_id}.npy"
    )

    try:

        if not source.exists():

            raise FileNotFoundError(
                f"Image not found: {source}"
            )

        image = preprocess_image(
            source
        )

        np.save(
            output,
            image.astype(
                np.float32
            )
        )

        success += 1

        if success % 20 == 0:

            print(
                f"Processed: {success}/{len(df)}"
            )

    except Exception as e:

        failed += 1

        failed_images.append(
            {
                "image": image_id,
                "error": str(e)
            }
        )

        print(
            f"FAILED: {image_id} -> {e}"
        )


# ============================================================
# SAVE FAILED LOG
# ============================================================

if failed_images:

    failed_df = pd.DataFrame(
        failed_images
    )

    failed_df.to_csv(
        OUTPUT_DIR
        / "failed_images.csv",
        index=False
    )


# ============================================================
# VERIFY
# ============================================================

npy_files = list(
    OUTPUT_DIR.glob("*.npy")
)

print()
print("=" * 70)
print("PREPROCESSING COMPLETE")
print("=" * 70)

print()
print("Expected images :", len(df))
print("Successfully processed:", success)
print("Failed           :", failed)
print("NPY files        :", len(npy_files))

print()

if len(npy_files) == len(df):

    print("STATUS: SUCCESS")

else:

    print("STATUS: CHECK FAILED FILES")

print()
print("Output:")
print(OUTPUT_DIR)