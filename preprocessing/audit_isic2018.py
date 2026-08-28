from pathlib import Path
from PIL import Image
import pandas as pd
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent

IMAGE_DIR = PROJECT_ROOT / "data" / "raw" / "ISIC2018" / "images"
MASK_DIR = PROJECT_ROOT / "data" / "raw" / "ISIC2018" / "masks"
METADATA_FILE = (
    PROJECT_ROOT
    / "data" / "raw" / "ISIC2018"
    / "metadata"
    / "ISIC2018_Task3_Training_GroundTruth.csv"
)

REPORT_DIR = (
    PROJECT_ROOT
    / "data" / "processed" / "ISIC2018" / "metadata"
)

REPORT_DIR.mkdir(parents=True, exist_ok=True)

AUDIT_FILE = REPORT_DIR / "dataset_audit.csv"

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png"}

NEAR_BLANK_THRESHOLD = 5
EXTREME_LOW = 20
EXTREME_HIGH = 235

print("=" * 60)
print("ISIC 2018 - FAST DATASET AUDIT")
print("=" * 60)

image_files = [
    p for p in IMAGE_DIR.iterdir()
    if p.is_file()
]

print(f"\nTotal images found: {len(image_files)}")

# ------------------------------------------------------------
# METADATA
# ------------------------------------------------------------

metadata = pd.read_csv(METADATA_FILE)

print(f"Metadata rows     : {len(metadata)}")
print(f"Metadata columns  : {metadata.columns.tolist()}")

# ------------------------------------------------------------
# AUDIT
# ------------------------------------------------------------

records = []

corrupted = 0
invalid_format = 0
non_rgb = 0
near_blank = 0
extreme_illumination = 0

widths = []
heights = []

total = len(image_files)

print("\n" + "=" * 60)
print("RUNNING FAST IMAGE QUALITY AUDIT")
print("=" * 60)

for index, image_path in enumerate(image_files, start=1):

    record = {
        "image": image_path.stem,
        "filename": image_path.name,
        "extension": image_path.suffix.lower(),
        "valid": False,
        "width": None,
        "height": None,
        "channels": None,
        "mode": None,
        "corrupted": False,
        "invalid_format": False,
        "non_rgb": False,
        "near_blank": False,
        "extreme_illumination": False
    }

    if image_path.suffix.lower() not in VALID_EXTENSIONS:

        record["invalid_format"] = True
        invalid_format += 1

        records.append(record)
        continue

    try:

        # Single image open
        with Image.open(image_path) as img:

            # PIL verification
            img.load()

            record["width"] = img.width
            record["height"] = img.height
            record["mode"] = img.mode

            widths.append(img.width)
            heights.append(img.height)

            if img.mode not in ["RGB", "RGBA"]:

                record["non_rgb"] = True
                non_rgb += 1

            rgb = img.convert("RGB")

            array = np.asarray(rgb)

            record["channels"] = array.shape[2]

            # Brightness
            gray = np.mean(array, axis=2)

            mean_brightness = float(gray.mean())

            if mean_brightness <= NEAR_BLANK_THRESHOLD:

                record["near_blank"] = True
                near_blank += 1

            if (
                mean_brightness <= EXTREME_LOW
                or mean_brightness >= EXTREME_HIGH
            ):

                record["extreme_illumination"] = True
                extreme_illumination += 1

            record["valid"] = True

    except Exception:

        record["corrupted"] = True
        corrupted += 1

    records.append(record)

    if index % 1000 == 0:

        print(f"Audited: {index}/{total}")


# ------------------------------------------------------------
# SAVE REPORT
# ------------------------------------------------------------

audit_df = pd.DataFrame(records)

audit_df.to_csv(
    AUDIT_FILE,
    index=False
)

# ------------------------------------------------------------
# SUMMARY
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("DATASET AUDIT SUMMARY")
print("=" * 60)

print(f"Total images             : {total}")
print(f"Valid images             : {audit_df['valid'].sum()}")
print(f"Corrupted images         : {corrupted}")
print(f"Invalid formats          : {invalid_format}")
print(f"Non-RGB images           : {non_rgb}")
print(f"Near-blank images        : {near_blank}")
print(f"Extreme illumination     : {extreme_illumination}")

if widths:

    print(f"\nMinimum width            : {min(widths)}")
    print(f"Maximum width            : {max(widths)}")
    print(f"Minimum height           : {min(heights)}")
    print(f"Maximum height           : {max(heights)}")

# ------------------------------------------------------------
# MASK COUNT
# ------------------------------------------------------------

if MASK_DIR.exists():

    mask_files = [
        p for p in MASK_DIR.iterdir()
        if p.is_file()
    ]

    print(f"\nMasks available          : {len(mask_files)}")

# ------------------------------------------------------------
# METADATA MATCHING
# ------------------------------------------------------------

image_ids = {
    p.stem for p in image_files
}

metadata_ids = set(
    metadata["image"].astype(str)
)

matched = image_ids.intersection(metadata_ids)

print("\n" + "=" * 60)
print("METADATA ↔ IMAGE CHECK")
print("=" * 60)

print(f"Metadata image IDs      : {len(metadata_ids)}")
print(f"Available image IDs     : {len(image_ids)}")
print(f"Matched IDs             : {len(matched)}")
print(f"Metadata IDs without image: {len(metadata_ids - image_ids)}")

print("\n" + "=" * 60)
print("AUDIT COMPLETE")
print("=" * 60)

print("\nReport saved to:")
print(AUDIT_FILE)

print("\nDone.")