from pathlib import Path
import cv2
import numpy as np
import pandas as pd


# ============================================================
# ISIC 2018 - TRAINING-ONLY DATA AUGMENTATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

MODEL_READY_DIR = (
    ROOT / "data" / "processed" / "ISIC2018" / "model_ready"
)

METADATA_DIR = (
    ROOT / "data" / "processed" / "ISIC2018" / "metadata"
)

OUTPUT_DIR = (
    ROOT / "data" / "processed" / "ISIC2018" / "augmented_train"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SPLIT_FILE = METADATA_DIR / "dataset_split_isic2018.csv"

TARGET_SIZE = (224, 224)

# Number of augmented versions created per training image
AUGMENTATIONS_PER_IMAGE = 1


print("=" * 60)
print("ISIC 2018 - TRAINING-ONLY DATA AUGMENTATION")
print("=" * 60)


# ============================================================
# LOAD DATASET SPLIT
# ============================================================

df = pd.read_csv(SPLIT_FILE)

train_df = df[df["split"] == "train"].copy()

print()
print(f"Total dataset images : {len(df)}")
print(f"Training images      : {len(train_df)}")
print(f"Validation images    : {len(df[df['split'] == 'validation'])}")
print(f"Test images          : {len(df[df['split'] == 'test'])}")
print()


# ============================================================
# AUGMENTATION FUNCTION
# ============================================================

def augment_image(image, seed):
    """
    Apply mild training-only augmentation.

    Operations:
    1. Horizontal flip
    2. Small rotation
    3. Small brightness/contrast change

    No augmentation is applied to validation/test images.
    """

    rng = np.random.default_rng(seed)

    augmented = image.copy()

    # --------------------------------------------------------
    # Random horizontal flip
    # --------------------------------------------------------

    if rng.random() < 0.5:

        augmented = cv2.flip(
            augmented,
            1
        )

    # --------------------------------------------------------
    # Small rotation
    # --------------------------------------------------------

    angle = rng.uniform(
        -15,
        15
    )

    height, width = augmented.shape[:2]

    center = (
        width // 2,
        height // 2
    )

    matrix = cv2.getRotationMatrix2D(
        center,
        angle,
        1.0
    )

    augmented = cv2.warpAffine(
        augmented,
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT
    )

    # --------------------------------------------------------
    # Brightness / contrast adjustment
    # --------------------------------------------------------

    alpha = rng.uniform(
        0.90,
        1.10
    )

    beta = rng.uniform(
        -10,
        10
    )

    augmented = cv2.convertScaleAbs(
        augmented,
        alpha=alpha,
        beta=beta
    )

    return augmented


# ============================================================
# PROCESS TRAINING IMAGES ONLY
# ============================================================

processed = 0
already_existed = 0
failed = 0


for i, row in enumerate(
    train_df.itertuples(index=False),
    start=1
):

    image_id = str(row.image)

    input_path = (
        MODEL_READY_DIR /
        f"{image_id}.npy"
    )

    if not input_path.exists():

        failed += 1

        print(
            f"Missing model-ready image: {image_id}"
        )

        continue

    try:

        # ----------------------------------------------------
        # Load normalized image
        # ----------------------------------------------------

        image = np.load(
            input_path
        )

        # Model-ready arrays are expected to be
        # CHW after ImageNet normalization.
        # Convert to HWC for OpenCV augmentation.

        if image.ndim != 3:

            raise ValueError(
                f"Unexpected image shape: {image.shape}"
            )

        if image.shape[0] == 3:

            image_hwc = np.transpose(
                image,
                (1, 2, 0)
            )

        else:

            image_hwc = image

        # ----------------------------------------------------
        # Convert normalized values back temporarily
        # to display-like 0-255 representation.
        # ----------------------------------------------------

        mean = np.array(
            [0.485, 0.456, 0.406],
            dtype=np.float32
        )

        std = np.array(
            [0.229, 0.224, 0.225],
            dtype=np.float32
        )

        image_hwc = (
            image_hwc * std + mean
        )

        image_hwc = np.clip(
            image_hwc,
            0,
            1
        )

        image_hwc = (
            image_hwc * 255
        ).astype(np.uint8)

        # ----------------------------------------------------
        # Create augmented images
        # ----------------------------------------------------

        for aug_index in range(
            AUGMENTATIONS_PER_IMAGE
        ):

            output_path = (
                OUTPUT_DIR /
                f"{image_id}_aug{aug_index + 1}.npy"
            )

            if output_path.exists():

                already_existed += 1

                continue

            seed = (
                i * 100 +
                aug_index
            )

            augmented = augment_image(
                image_hwc,
                seed
            )

            # ------------------------------------------------
            # Convert back to [0,1]
            # ------------------------------------------------

            augmented = (
                augmented.astype(
                    np.float32
                ) / 255.0
            )

            # ------------------------------------------------
            # ImageNet normalization
            # ------------------------------------------------

            augmented = (
                augmented - mean
            ) / std

            # ------------------------------------------------
            # Convert HWC -> CHW
            # ------------------------------------------------

            augmented = np.transpose(
                augmented,
                (2, 0, 1)
            )

            np.save(
                output_path,
                augmented.astype(
                    np.float32
                )
            )

            processed += 1

    except Exception as e:

        failed += 1

        print(
            f"Failed: {image_id} -> {e}"
        )

    if (
        i % 500 == 0
        or i == len(train_df)
    ):

        print(
            f"Processed: {i}/{len(train_df)}"
        )


# ============================================================
# SUMMARY
# ============================================================

print()
print("=" * 60)
print("TRAINING AUGMENTATION RESULT")
print("=" * 60)

print(
    f"Training images          : {len(train_df)}"
)

print(
    f"Newly augmented images   : {processed}"
)

print(
    f"Already existed         : {already_existed}"
)

print(
    f"Failed                  : {failed}"
)

print()
print(
    "Validation images were NOT augmented."
)

print(
    "Test images were NOT augmented."
)

print()
print(
    "Output location:"
)

print(
    OUTPUT_DIR
)

print()
print("Done.")