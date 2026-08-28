from pathlib import Path
import pandas as pd
from PIL import Image

print("=" * 60)
print("ISIC 2018 - IMAGE STANDARDIZATION")
print("=" * 60)

# ---------------------------------------------------------
# PATHS
# ---------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

RAW_IMAGES = (
    ROOT
    / "data"
    / "raw"
    / "ISIC2018"
    / "images"
)

SPLIT_FILE = (
    ROOT
    / "data"
    / "processed"
    / "ISIC2018"
    / "metadata"
    / "dataset_split_isic2018.csv"
)

OUTPUT_DIR = (
    ROOT
    / "data"
    / "processed"
    / "ISIC2018"
    / "images"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------
# SETTINGS
# ---------------------------------------------------------

TARGET_SIZE = (224, 224)

# ---------------------------------------------------------
# LOAD SPLIT FILE
# ---------------------------------------------------------

if not SPLIT_FILE.exists():
    raise FileNotFoundError(
        f"Split file not found:\n{SPLIT_FILE}"
    )

df = pd.read_csv(SPLIT_FILE)

print(f"\nLabeled images from split: {len(df)}")

# ---------------------------------------------------------
# PROCESS IMAGES
# ---------------------------------------------------------

processed = 0
failed = 0
skipped = 0

total = len(df)

for index, row in df.iterrows():

    image_id = str(row["image"])

    input_path = RAW_IMAGES / f"{image_id}.jpg"
    output_path = OUTPUT_DIR / f"{image_id}.jpg"

    # Existing file
    if output_path.exists():
        skipped += 1
        continue

    if not input_path.exists():

        print(
            f"\nWARNING: Image not found: {image_id}"
        )

        failed += 1
        continue

    try:

        with Image.open(input_path) as img:

            # -------------------------------------------------
            # RGB CONVERSION
            # -------------------------------------------------

            img = img.convert("RGB")

            # -------------------------------------------------
            # ASPECT-RATIO PRESERVING RESIZE
            # -------------------------------------------------

            img.thumbnail(
                TARGET_SIZE,
                Image.Resampling.LANCZOS
            )

            # -------------------------------------------------
            # CREATE 224x224 CANVAS
            # -------------------------------------------------

            canvas = Image.new(
                "RGB",
                TARGET_SIZE,
                (0, 0, 0)
            )

            # Center image
            x = (TARGET_SIZE[0] - img.width) // 2
            y = (TARGET_SIZE[1] - img.height) // 2

            canvas.paste(img, (x, y))

            # -------------------------------------------------
            # SAVE
            # -------------------------------------------------

            canvas.save(
                output_path,
                "JPEG",
                quality=95
            )

            processed += 1

    except Exception as e:

        print(
            f"\nFAILED: {image_id} -> {e}"
        )

        failed += 1

    # ---------------------------------------------------------
    # PROGRESS
    # ---------------------------------------------------------

    current = index + 1

    if current % 500 == 0 or current == total:

        print(
            f"Processed: {current}/{total}"
        )

# ---------------------------------------------------------
# RESULT
# ---------------------------------------------------------

print("\n" + "=" * 60)
print("STANDARDIZATION RESULT")
print("=" * 60)

print(f"Newly processed : {processed}")
print(f"Already existed : {skipped}")
print(f"Failed          : {failed}")

print("\nExpected total standardized images:")

final_count = len(
    list(OUTPUT_DIR.glob("*.jpg"))
)

print(f"{final_count}")

print("\nOutput location:")
print(OUTPUT_DIR)

print("\nDone.")