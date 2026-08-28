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
# HAM10000 - RESNET101 TEST EVALUATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

# ------------------------------------------------------------
# Paths
# ------------------------------------------------------------

MODEL_READY_DIR = (
    ROOT
    / "data"
    / "processed"
    / "HAM10000"
    / "model_ready"
)

SPLIT_FILE = (
    ROOT
    / "data"
    / "processed"
    / "HAM10000"
    / "metadata"
    / "dataset_split_ham10000.csv"
)

MODEL_PATH = (
    ROOT
    / "results"
    / "HAM10000"
    / "checkpoints"
    / "ResNet101_best.keras"
)

OUTPUT_DIR = (
    ROOT
    / "results"
    / "HAM10000"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

CSV_OUTPUT = (
    OUTPUT_DIR
    / "ResNet101_test_results.csv"
)

JSON_OUTPUT = (
    OUTPUT_DIR
    / "ResNet101_test_results.json"
)


# ============================================================
# CONFIGURATION
# ============================================================

BATCH_SIZE = 32


print("=" * 70)
print("HAM10000 - RESNET101 TEST EVALUATION")
print("=" * 70)


# ============================================================
# CHECK REQUIRED FILES
# ============================================================

if not SPLIT_FILE.exists():

    raise FileNotFoundError(
        f"Dataset split file not found:\n{SPLIT_FILE}"
    )


if not MODEL_PATH.exists():

    raise FileNotFoundError(
        f"ResNet101 model not found:\n{MODEL_PATH}"
    )


if not MODEL_READY_DIR.exists():

    raise FileNotFoundError(
        f"Model-ready directory not found:\n{MODEL_READY_DIR}"
    )


# ============================================================
# LOAD DATASET SPLIT
# ============================================================

print()
print("LOADING DATASET SPLIT")
print("-" * 70)

df = pd.read_csv(
    SPLIT_FILE
)

test_df = df[
    df["split"] == "test"
].copy()

print(
    f"Total dataset samples : {len(df)}"
)

print(
    f"Test samples          : {len(test_df)}"
)


# ============================================================
# CHECK DATASET COLUMNS
# ============================================================

print()
print("CHECKING DATASET COLUMNS")
print("-" * 70)

print(
    "Columns:",
    list(test_df.columns)
)


# ============================================================
# IDENTIFY IMAGE COLUMN
# ============================================================

possible_image_columns = [
    "image",
    "image_id"
]

image_column = None

for column in possible_image_columns:

    if column in test_df.columns:

        image_column = column
        break


if image_column is None:

    raise ValueError(
        "Could not find image column. "
        f"Available columns: {list(test_df.columns)}"
    )


print(
    f"Using image column: {image_column}"
)


# ============================================================
# CHECK LABEL COLUMN
# ============================================================

if "binary_label" not in test_df.columns:

    raise ValueError(
        "Required column 'binary_label' not found."
    )


# ============================================================
# TEST CLASS DISTRIBUTION
# ============================================================

print()
print("TEST CLASS DISTRIBUTION")
print("-" * 70)

print(
    test_df["binary_label"].value_counts().sort_index()
)

print()
print("0 = Non-melanoma")
print("1 = Melanoma")


# ============================================================
# LOAD TEST DATA
# ============================================================

print()
print("LOADING TEST DATA")
print("-" * 70)


X_test = []
y_test = []

missing_images = []


for row in test_df.itertuples(
    index=False
):

    # --------------------------------------------------------
    # Get image ID
    # --------------------------------------------------------

    image_id = str(
        getattr(
            row,
            image_column
        )
    )

    # --------------------------------------------------------
    # Remove accidental .npy extension
    # --------------------------------------------------------

    if image_id.endswith(".npy"):

        image_id = image_id[:-4]

    # --------------------------------------------------------
    # Locate model-ready array
    # --------------------------------------------------------

    image_path = (
        MODEL_READY_DIR
        / f"{image_id}.npy"
    )

    if not image_path.exists():

        missing_images.append(
            image_id
        )

        continue

    try:

        image = np.load(
            image_path,
            allow_pickle=False
        )

        # ----------------------------------------------------
        # Validate image
        # ----------------------------------------------------

        if image.shape != (
            224,
            224,
            3
        ):

            raise ValueError(
                f"Unexpected shape {image.shape}"
            )

        if image.dtype != np.float32:

            image = image.astype(
                np.float32
            )

        X_test.append(
            image
        )

        y_test.append(
            int(
                getattr(
                    row,
                    "binary_label"
                )
            )
        )

    except Exception as e:

        print(
            f"Failed loading {image_id}: {e}"
        )

        missing_images.append(
            image_id
        )


# ============================================================
# CONVERT TO NUMPY
# ============================================================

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
    f"Missing images: {len(missing_images)}"
)


# ============================================================
# VERIFY TEST DATA
# ============================================================

if len(X_test) == 0:

    raise RuntimeError(
        "No test images were loaded."
    )


if len(X_test) != len(test_df):

    raise RuntimeError(
        "Number of loaded test images does not "
        "match expected test samples."
    )


if len(y_test) != len(test_df):

    raise RuntimeError(
        "Number of labels does not match "
        "expected test samples."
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

model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)

print()
print("Model loaded successfully.")


# ============================================================
# GENERATE PREDICTIONS
# ============================================================

print()
print("GENERATING PREDICTIONS")
print("-" * 70)


y_prob = model.predict(
    X_test,
    batch_size=BATCH_SIZE,
    verbose=1
)


# ============================================================
# FLATTEN PREDICTIONS
# ============================================================

y_prob = np.asarray(
    y_prob
).reshape(-1)


# ============================================================
# BINARY PREDICTIONS
# ============================================================

THRESHOLD = 0.5

y_pred = (
    y_prob >= THRESHOLD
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
    y_prob
)


# ============================================================
# CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=[0, 1]
)

TN, FP, FN, TP = cm.ravel()


# ============================================================
# SPECIFICITY
# ============================================================

if (
    TN + FP
) > 0:

    specificity = (
        TN
        /
        (
            TN + FP
        )
    )

else:

    specificity = 0.0


# ============================================================
# PRINT RESULTS
# ============================================================

print()
print("=" * 70)
print("RESNET101 RESULTS")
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
print(f"TN = {TN}")
print(f"FP = {FP}")
print(f"FN = {FN}")
print(f"TP = {TP}")


# ============================================================
# SAVE RESULTS TO CSV
# ============================================================

results_df = pd.DataFrame(
    [
        {
            "Model": "ResNet101",
            "Dataset": "HAM10000",
            "Accuracy": accuracy * 100,
            "Precision": precision * 100,
            "Sensitivity": sensitivity * 100,
            "Specificity": specificity * 100,
            "F1-Score": f1 * 100,
            "ROC-AUC": roc_auc * 100,
            "TN": int(TN),
            "FP": int(FP),
            "FN": int(FN),
            "TP": int(TP),
        }
    ]
)


results_df.to_csv(
    CSV_OUTPUT,
    index=False
)


# ============================================================
# SAVE RESULTS TO JSON
# ============================================================

results_json = {

    "model": "ResNet101",

    "dataset": "HAM10000",

    "test_samples": int(
        len(y_test)
    ),

    "threshold": THRESHOLD,

    "accuracy": float(
        accuracy
    ),

    "precision": float(
        precision
    ),

    "sensitivity": float(
        sensitivity
    ),

    "specificity": float(
        specificity
    ),

    "f1_score": float(
        f1
    ),

    "roc_auc": float(
        roc_auc
    ),

    "confusion_matrix": {

        "TN": int(TN),

        "FP": int(FP),

        "FN": int(FN),

        "TP": int(TP)
    }

}


with open(
    JSON_OUTPUT,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        results_json,
        f,
        indent=4
    )


# ============================================================
# FINAL MESSAGE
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