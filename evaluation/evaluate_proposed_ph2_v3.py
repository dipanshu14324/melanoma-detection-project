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
# PH2 - PROPOSED MODEL TEST EVALUATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

MODEL_READY_DIR = (
    ROOT
    / "data"
    / "processed"
    / "PH2"
    / "model_ready"
)

SPLIT_FILE = (
    ROOT
    / "data"
    / "processed"
    / "PH2"
    / "metadata"
    / "dataset_split_ph2.csv"
)

MODEL_PATH = (
    ROOT
    / "results"
    / "PH2"
    / "checkpoints"
    / "ProposedModelV3_best.keras"
)

RESULTS_DIR = (
    ROOT
    / "results"
    / "PH2"
)

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)

CSV_RESULT = (
    RESULTS_DIR
    / "ProposedModelV3_test_results.csv"
)

JSON_RESULT = (
    RESULTS_DIR
    / "ProposedModelV3_test_results.json"
)

BATCH_SIZE = 16


# ============================================================
# START
# ============================================================

print("=" * 70)
print("PH2 - PROPOSED MODEL TEST EVALUATION")
print("=" * 70)


# ============================================================
# CHECK MODEL
# ============================================================

print()
print("CHECKING MODEL")
print("-" * 70)

print(f"Model path: {MODEL_PATH}")

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model not found: {MODEL_PATH}"
    )

print("Model exists: True")


# ============================================================
# LOAD DATASET SPLIT
# ============================================================

print()
print("LOADING DATASET SPLIT")
print("-" * 70)

df = pd.read_csv(
    SPLIT_FILE
)

required_columns = [
    "image",
    "binary_label",
    "split"
]

missing_columns = [
    col
    for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

test_df = df[
    df["split"] == "test"
].copy()

print(
    f"Test samples: {len(test_df)}"
)

print()
print("TEST CLASS DISTRIBUTION")

print(
    test_df["binary_class"].value_counts()
)


# ============================================================
# LOAD TEST DATA
# ============================================================

print()
print("LOADING TEST DATA")
print("-" * 70)

X_test = []
y_test = []
image_ids = []

for row in test_df.itertuples(
    index=False
):

    image_id = str(
        row.image
    ).strip()

    image_path = (
        MODEL_READY_DIR
        / f"{image_id}.npy"
    )

    if not image_path.exists():

        raise FileNotFoundError(
            f"Missing test image: {image_path}"
        )

    image = np.load(
        image_path,
        allow_pickle=False
    )

    image = image.astype(
        np.float32
    )

    if image.shape != (
        224,
        224,
        3
    ):

        raise ValueError(
            f"Unexpected shape for "
            f"{image_id}: {image.shape}"
        )

    X_test.append(image)

    y_test.append(
        int(row.binary_label)
    )

    image_ids.append(
        image_id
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
    f"Loaded test images: {len(X_test)}"
)

print(
    f"X_test shape: {X_test.shape}"
)

print(
    f"y_test shape: {y_test.shape}"
)


# ============================================================
# LOAD MODEL
# ============================================================

print()
print("LOADING PROPOSED MODEL")
print("-" * 70)

model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)

print(
    "Model loaded successfully."
)


# ============================================================
# GENERATE PREDICTIONS
# ============================================================

print()
print("GENERATING TEST PREDICTIONS")
print("-" * 70)

y_probability = model.predict(
    X_test,
    batch_size=BATCH_SIZE,
    verbose=1
)

y_probability = (
    y_probability.reshape(-1)
)

y_prediction = (
    y_probability >= 0.5
).astype(np.int32)


# ============================================================
# CALCULATE METRICS
# ============================================================

print()
print("CALCULATING METRICS")
print("-" * 70)

accuracy = accuracy_score(
    y_test,
    y_prediction
)

precision = precision_score(
    y_test,
    y_prediction,
    zero_division=0
)

sensitivity = recall_score(
    y_test,
    y_prediction,
    zero_division=0
)

f1 = f1_score(
    y_test,
    y_prediction,
    zero_division=0
)

roc_auc = roc_auc_score(
    y_test,
    y_probability
)


# ============================================================
# CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    y_test,
    y_prediction,
    labels=[0, 1]
)

tn, fp, fn, tp = cm.ravel()

specificity = (
    tn / (tn + fp)
    if (tn + fp) > 0
    else 0.0
)


# ============================================================
# PRINT RESULTS
# ============================================================

print()
print("=" * 70)
print("PROPOSED MODEL - PH2 TEST RESULTS")
print("=" * 70)

print()

print(
    f"Accuracy     : {accuracy:.4f} "
    f"({accuracy * 100:.2f}%)"
)

print(
    f"Precision    : {precision:.4f} "
    f"({precision * 100:.2f}%)"
)

print(
    f"Sensitivity  : {sensitivity:.4f} "
    f"({sensitivity * 100:.2f}%)"
)

print(
    f"Specificity  : {specificity:.4f} "
    f"({specificity * 100:.2f}%)"
)

print(
    f"F1-score     : {f1:.4f} "
    f"({f1 * 100:.2f}%)"
)

print(
    f"ROC-AUC      : {roc_auc:.4f} "
    f"({roc_auc * 100:.2f}%)"
)

print()

print("CONFUSION MATRIX")

print(cm)

print()

print(f"TN = {tn}")
print(f"FP = {fp}")
print(f"FN = {fn}")
print(f"TP = {tp}")


# ============================================================
# SAVE RESULTS
# ============================================================

results = {

    "Model": "ProposedModelV3",

    "Dataset": "PH2",

    "Accuracy": float(
        accuracy
    ),

    "Precision": float(
        precision
    ),

    "Sensitivity": float(
        sensitivity
    ),

    "Specificity": float(
        specificity
    ),

    "F1-Score": float(
        f1
    ),

    "ROC-AUC": float(
        roc_auc
    ),

    "TN": int(tn),

    "FP": int(fp),

    "FN": int(fn),

    "TP": int(tp),

    "Test_Samples": int(
        len(y_test)
    )
}


results_df = pd.DataFrame(
    [results]
)

results_df.to_csv(
    CSV_RESULT,
    index=False
)


with open(
    JSON_RESULT,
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
print("PROPOSED MODEL EVALUATION COMPLETE")
print("=" * 70)

print()

print(
    f"CSV result  : {CSV_RESULT}"
)

print(
    f"JSON result : {JSON_RESULT}"
)

print()
print("No training was performed.")
print("Best Proposed Model checkpoint was evaluated.")
print("Done.")
