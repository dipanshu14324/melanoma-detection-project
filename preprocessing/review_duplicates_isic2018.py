from pathlib import Path
import pandas as pd


# ============================================================
# ISIC 2018 - DUPLICATE REVIEW WITH DIAGNOSIS LABELS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

METADATA_FILE = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "ISIC2018"
    / "metadata"
    / "ISIC2018_Task3_Training_GroundTruth.csv"
)

EXACT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "ISIC2018"
    / "metadata"
    / "exact_duplicates_isic2018.csv"
)

PERCEPTUAL_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "ISIC2018"
    / "metadata"
    / "perceptual_duplicates_isic2018.csv"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "ISIC2018"
    / "metadata"
    / "duplicate_review_isic2018.csv"
)


print("=" * 60)
print("ISIC 2018 - DUPLICATE REVIEW")
print("=" * 60)


# ------------------------------------------------------------
# LOAD METADATA
# ------------------------------------------------------------

metadata = pd.read_csv(METADATA_FILE)

metadata["image"] = metadata["image"].astype(str)

diagnosis_columns = [
    "MEL",
    "NV",
    "BCC",
    "AKIEC",
    "BKL",
    "DF",
    "VASC"
]


def get_diagnosis(row):

    for diagnosis in diagnosis_columns:

        if row.get(diagnosis, 0) == 1:

            return diagnosis

    return "UNKNOWN"


metadata["diagnosis"] = metadata.apply(
    get_diagnosis,
    axis=1
)

metadata_lookup = metadata.set_index("image").to_dict(
    orient="index"
)


# ------------------------------------------------------------
# HELPER
# ------------------------------------------------------------

def get_label(image_name):

    image_id = Path(image_name).stem

    info = metadata_lookup.get(image_id)

    if info is None:

        return "NOT_IN_TASK3"

    return info["diagnosis"]


def add_group_rows(
    rows,
    duplicate_type,
    group_id,
    image_names
):

    for image_name in image_names:

        rows.append(
            {
                "duplicate_type": duplicate_type,
                "group_id": group_id,
                "image": image_name,
                "diagnosis": get_label(image_name)
            }
        )


# ------------------------------------------------------------
# READ EXACT DUPLICATES
# ------------------------------------------------------------

review_rows = []

if EXACT_FILE.exists():

    exact_df = pd.read_csv(EXACT_FILE)

    for _, row in exact_df.iterrows():

        image_names = [
            x.strip()
            for x in str(row["images"]).split("|")
        ]

        add_group_rows(
            review_rows,
            "EXACT",
            row["sha256"],
            image_names
        )


# ------------------------------------------------------------
# READ PERCEPTUAL DUPLICATES
# ------------------------------------------------------------

if PERCEPTUAL_FILE.exists():

    perceptual_df = pd.read_csv(PERCEPTUAL_FILE)

    for _, row in perceptual_df.iterrows():

        image_names = [
            x.strip()
            for x in str(row["images"]).split("|")
        ]

        add_group_rows(
            review_rows,
            "PERCEPTUAL",
            row["group_id"],
            image_names
        )


# ------------------------------------------------------------
# CREATE REVIEW DATAFRAME
# ------------------------------------------------------------

review_df = pd.DataFrame(
    review_rows,
    columns=[
        "duplicate_type",
        "group_id",
        "image",
        "diagnosis"
    ]
)


# ------------------------------------------------------------
# ADD GROUP DIAGNOSIS INFORMATION
# ------------------------------------------------------------

group_info = []

for (
    duplicate_type,
    group_id
), group in review_df.groupby(
    ["duplicate_type", "group_id"]
):

    labels = sorted(
        group["diagnosis"].unique()
    )

    group_info.append(
        {
            "duplicate_type": duplicate_type,
            "group_id": group_id,
            "image_count": len(group),
            "diagnoses": " | ".join(labels),
            "same_diagnosis": len(labels) == 1
        }
    )


group_df = pd.DataFrame(group_info)


# ------------------------------------------------------------
# MERGE GROUP INFORMATION
# ------------------------------------------------------------

review_df = review_df.merge(
    group_df,
    on=[
        "duplicate_type",
        "group_id"
    ],
    how="left"
)


# ------------------------------------------------------------
# SAVE
# ------------------------------------------------------------

review_df.to_csv(
    OUTPUT_FILE,
    index=False
)


# ------------------------------------------------------------
# SUMMARY
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("DUPLICATE REVIEW SUMMARY")
print("=" * 60)

print(
    f"Review records          : {len(review_df)}"
)

print(
    f"Exact duplicate records : "
    f"{len(review_df[review_df['duplicate_type'] == 'EXACT'])}"
)

print(
    f"Perceptual records      : "
    f"{len(review_df[review_df['duplicate_type'] == 'PERCEPTUAL'])}"
)

if not review_df.empty:

    exact_groups = review_df[
        review_df["duplicate_type"] == "EXACT"
    ]["group_id"].nunique()

    perceptual_groups = review_df[
        review_df["duplicate_type"] == "PERCEPTUAL"
    ]["group_id"].nunique()

    print(
        f"Exact duplicate groups : {exact_groups}"
    )

    print(
        f"Perceptual groups      : {perceptual_groups}"
    )

    print("\nDiagnosis distribution:")

    print(
        review_df["diagnosis"]
        .value_counts()
        .to_string()
    )

    print("\nGroups containing multiple diagnoses:")

    mixed_groups = group_df[
        group_df["same_diagnosis"] == False
    ]

    if len(mixed_groups) == 0:

        print("None found.")

    else:

        print(
            mixed_groups.to_string(index=False)
        )


print("\nReport saved to:")
print(OUTPUT_FILE)

print("\nDone.")