from pathlib import Path
import json

import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)


# ============================================================
# HAM10000 - EFFICIENTNETV2B0 TEST EVALUATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

BASE_DIR = ROOT / "data" / "processed" / "HAM10000"

SPLIT_FILE = (
    BASE_DIR
    / "metadata"
    / "dataset_split_ham10000.csv"
)

MODEL_READY_DIR = (
    BASE_DIR
    / "model_ready"
)

MODEL_PATH = (
    ROOT
    / "results"
    / "HAM10000"
    / "checkpoints"
    / "EfficientNetV2B0_best.keras"
)

RESULTS_DIR = (
    ROOT
    / "results"
    / "HAM10000"
)

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)

CSV_OUTPUT = (
    RESULTS_DIR
    / "EfficientNetV2B0_test_results.csv"
)

JSON_OUTPUT = (
    RESULTS_DIR
    / "EfficientNetV2B0_test_results.json"
)

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32


print("=" * 70)
print("HAM10000 - EFFICIENTNETV2B0 TEST EVALUATION")
print("=" * 70)


# ============================================================
# LOAD DATASET SPLIT
# ============================================================

print()
print("TEST DATASET")
print("-" * 70)

df = pd.read_csv(SPLIT_FILE)

test_df = df[
    df["split"] == "test"
].copy()

print(
    f"Total test samples : {len(test_df)}"
)

print(
    test_df["binary_label"].value_counts()
)

print()
print(
    "0 = Non-melanoma"
)

print(
    "1 = Melanoma"
)


# ============================================================
# FIND IMAGE COLUMN
# ============================================================

print()
print("CHECKING DATASET COLUMNS")
print("-" * 70)

print(
    "Columns:",
    list(test_df.columns)
)


# HAM10000 split normally uses image_id.
if "image_id" in test_df.columns:

    IMAGE_COLUMN = "image_id"

elif "image" in test_df.columns:

    IMAGE_COLUMN = "image"

else:

    raise ValueError(
        "Could not find image column. "
        "Expected 'image_id' or 'image'."
    )


if "binary_label" not in test_df.columns:

    raise ValueError(
        "binary_label column is missing."
    )


print(
    f"Using image column: {IMAGE_COLUMN}"
)


# ============================================================
# LOAD TEST DATA
# ============================================================

print()
print("LOADING TEST DATA")
print("-" * 70)


X_test = []
y_test = []

missing_images = 0


for row in test_df.itertuples(index=False):

    image_id = str(
        getattr(
            row,
            IMAGE_COLUMN
        )
    )

    # Remove possible extension
    image_id = Path(
        image_id
    ).stem

    image_path = (
        MODEL_READY_DIR
        / f"{image_id}.npy"
    )

    if not image_path.exists():

        missing_images += 1

        continue

    try:

        image = np.load(
            image_path,
            allow_pickle=False
        )

        # Expected HWC
        if image.shape != (
            224,
            224,
            3
        ):

            raise ValueError(
                f"Unexpected shape "
                f"{image.shape}"
            )

        X_test.append(
            image.astype(
                np.float32
            )
        )

        label = int(
            getattr(
                row,
                "binary_label"
            )
        )

        y_test.append(
            label
        )

    except Exception as e:

        print(
            f"ERROR loading {image_id}: {e}"
        )


X_test = np.asarray(
    X_test,
    dtype=np.float32
)

y_test = np.asarray(
    y_test,
    dtype=np.int32
)


print(
    f"X_test shape: {X_test.shape}"
)

print(
    f"y_test shape: {y_test.shape}"
)

print(
    f"Missing images: {missing_images}"
)


if len(X_test) == 0:

    raise ValueError(
        "No test images were loaded."
    )


# ============================================================
# LOAD MODEL
# ============================================================

print()
print("LOADING MODEL")
print("-" * 70)

print(
    f"Model: {MODEL_PATH}"
)


if not MODEL_PATH.exists():

    raise FileNotFoundError(
        f"Model not found:\n{MODEL_PATH}"
    )


model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)

print()
print(
    "Model loaded successfully."
)


# ============================================================
# GENERATE PREDICTIONS
# ============================================================

print()
print("GENERATING PREDICTIONS")
print("-" * 70)


probabilities = model.predict(
    X_test,
    batch_size=BATCH_SIZE,
    verbose=1
)


# Handle shape (N, 1)
probabilities = np.asarray(
    probabilities
).reshape(-1)


# Binary threshold
y_pred = (
    probabilities >= 0.5
).astype(
    np.int32
)


# ============================================================
# CALCULATE METRICS
# ============================================================

accuracy = accuracy_score(
    y_test,
    y_pred
)

precision = precision_score(
    y_test,
    y_pred,
    zero_division=0
)

sensitivity = recall_score(
    y_test,
    y_pred,
    zero_division=0
)

f1 = f1_score(
    y_test,
    y_pred,
    zero_division=0
)

roc_auc = roc_auc_score(
    y_test,
    probabilities
)


# ============================================================
# CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=[0, 1]
)

TN = int(cm[0, 0])
FP = int(cm[0, 1])
FN = int(cm[1, 0])
TP = int(cm[1, 1])


specificity = (
    TN / (TN + FP)
    if (TN + FP) > 0
    else 0.0
)


# ============================================================
# PRINT RESULTS
# ============================================================

print()
print("=" * 70)
print("EFFICIENTNETV2B0 RESULTS")
print("=" * 70)

print(
    f"Accuracy    : {accuracy:.4f} "
    f"({accuracy * 100:.2f}%)"
)

print(
    f"Precision   : {precision:.4f} "
    f"({precision * 100:.2f}%)"
)

print(
    f"Sensitivity : {sensitivity:.4f} "
    f"({sensitivity * 100:.2f}%)"
)

print(
    f"Specificity : {specificity:.4f} "
    f"({specificity * 100:.2f}%)"
)

print(
    f"F1-score    : {f1:.4f} "
    f"({f1 * 100:.2f}%)"
)

print(
    f"ROC-AUC     : {roc_auc:.4f} "
    f"({roc_auc * 100:.2f}%)"
)


# ============================================================
# CONFUSION MATRIX
# ============================================================

print()
print("CONFUSION MATRIX")
print("-" * 70)

print(cm)

print()

print(
    f"TN = {TN}"
)

print(
    f"FP = {FP}"
)

print(
    f"FN = {FN}"
)

print(
    f"TP = {TP}"
)


# ============================================================
# SAVE CSV
# ============================================================

results = {

    "Model":
        "EfficientNetV2B0",

    "Accuracy":
        float(accuracy),

    "Precision":
        float(precision),

    "Sensitivity":
        float(sensitivity),

    "Specificity":
        float(specificity),

    "F1-score":
        float(f1),

    "ROC-AUC":
        float(roc_auc),

    "TN":
        TN,

    "FP":
        FP,

    "FN":
        FN,

    "TP":
        TP
}


results_df = pd.DataFrame(
    [results]
)

results_df.to_csv(
    CSV_OUTPUT,
    index=False
)


# ============================================================
# SAVE JSON
# ============================================================

with open(
    JSON_OUTPUT,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        results,
        f,
        indent=4
    )


# ============================================================
# COMPLETE
# ============================================================

print()
print("=" * 70)
print("EVALUATION COMPLETE")
print("=" * 70)

print()
print(
    f"CSV saved: {CSV_OUTPUT}"
)

print(
    f"JSON saved: {JSON_OUTPUT}"
)

print()
print("Done.")