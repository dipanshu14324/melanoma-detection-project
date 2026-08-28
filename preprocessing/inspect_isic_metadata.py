from pathlib import Path
import pandas as pd


# ============================================================
# ISIC 2018 - METADATA INSPECTION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DIR = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "ISIC2018"
)

print("=" * 60)
print("ISIC 2018 - METADATA INSPECTION")
print("=" * 60)

print("\nSearching metadata files in:")
print(RAW_DIR)


# ------------------------------------------------------------
# FIND ALL CSV FILES
# ------------------------------------------------------------

csv_files = list(RAW_DIR.rglob("*.csv"))

print("\nCSV files found:", len(csv_files))

for file in csv_files:
    print(" ", file)


# ------------------------------------------------------------
# INSPECT EACH CSV
# ------------------------------------------------------------

for csv_file in csv_files:

    print("\n" + "=" * 60)
    print("FILE")
    print("=" * 60)

    print(csv_file)

    try:

        df = pd.read_csv(csv_file)

        print("\nShape:")
        print(df.shape)

        print("\nColumns:")

        for column in df.columns:
            print(" ", column)

        print("\nFirst 3 rows:")

        print(
            df.head(3).to_string(index=False)
        )

    except Exception as e:

        print("\nCould not read file:")
        print(e)


# ------------------------------------------------------------
# SEARCH FOR GROUPING COLUMNS
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("GROUP / PATIENT / LESION METADATA SEARCH")
print("=" * 60)

keywords = [
    "patient",
    "lesion",
    "case",
    "subject",
    "group",
    "study",
    "acquisition"
]

for csv_file in csv_files:

    try:

        df = pd.read_csv(csv_file)

        matching_columns = []

        for column in df.columns:

            column_lower = str(column).lower()

            for keyword in keywords:

                if keyword in column_lower:

                    matching_columns.append(column)
                    break

        if matching_columns:

            print("\nFile:")
            print(csv_file)

            print("Possible grouping columns:")

            for column in matching_columns:
                print(" ", column)

    except Exception:
        pass


print("\n" + "=" * 60)
print("INSPECTION COMPLETE")
print("=" * 60)