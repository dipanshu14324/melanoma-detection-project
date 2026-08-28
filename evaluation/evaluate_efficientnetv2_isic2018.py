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
    confusion_matrix,
)

# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

MODEL_READY_DIR = (
    ROOT / "data" / "processed" / "ISIC2018" / "model_ready"
)

SPLIT_FILE = (
    ROOT / "data" / "processed" / "ISIC2018"
    / "metadata" / "dataset_split_isic2018.csv"
)

CHECKPOINT = (
    ROOT / "results" / "ISIC2018" / "checkpoints"
    / "EfficientNetV2_best.keras"
)

OUTPUT_DIR = (
    ROOT / "results" / "ISIC2018"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

# ============================================================
# LOAD TEST DATA
# ============================================================

print("=" * 70)
print("ISIC 2018 - EfficientNetV2 TEST EVALUATION")
print("=" * 70)

df = pd.read_csv(SPLIT_FILE)

test_df = df[
    df["split"] == "test"
].copy()

print()
print("TEST DATASET")
print("-" * 70)

print(f"Total test samples : {len(test_df)}")

print(
    test_df["binary_label"]
    .value_counts()
    .sort_index()
)

# ============================================================
# LOAD TEST ARRAYS
# ============================================================

X_test = []
y_test = []

print()
print("LOADING TEST DATA")
print("-" * 70)

for image_id, label in zip(
    test_df["image"],
    test_df["binary_label"]
):

    path = (
        MODEL_READY_DIR
        / f"{image_id}.npy"
    )

    X_test.append(
        np.load(path).astype(
            np.float32
        )
    )

    y_test.append(
        int(label)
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

# ============================================================
# LOAD MODEL
# ============================================================

print()
print("LOADING MODEL")
print("-" * 70)

print(
    f"Checkpoint: {CHECKPOINT}"
)

model = tf.keras.models.load_model(
    CHECKPOINT
)

print("Model loaded successfully.")

# ============================================================
# PREDICTIONS
# ============================================================

print()
print("GENERATING PREDICTIONS")
print("-" * 70)

probabilities = (
    model.predict(
        X_test,
        batch_size=32,
        verbose=1
    )
    .reshape(-1)
)

predictions = (
    probabilities >= 0.5
).astype(int)

# ============================================================
# METRICS
# ============================================================

accuracy = accuracy_score(
    y_test,
    predictions
)

precision = precision_score(
    y_test,
    predictions,
    zero_division=0
)

sensitivity = recall_score(
    y_test,
    predictions,
    zero_division=0
)

f1 = f1_score(
    y_test,
    predictions,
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
    predictions,
    labels=[0, 1]
)

tn, fp, fn, tp = cm.ravel()

specificity = (
    tn / (tn + fp)
    if (tn + fp) > 0
    else 0.0
)

# ============================================================
# DISPLAY RESULTS
# ============================================================

print()
print("=" * 70)
print("EFFICIENTNETV2 RESULTS")
print("=" * 70)

print(
    f"Accuracy    : {accuracy:.4f} ({accuracy * 100:.2f}%)"
)

print(
    f"Precision   : {precision:.4f} ({precision * 100:.2f}%)"
)

print(
    f"Sensitivity : {sensitivity:.4f} ({sensitivity * 100:.2f}%)"
)

print(
    f"Specificity : {specificity:.4f} ({specificity * 100:.2f}%)"
)

print(
    f"F1-score    : {f1:.4f} ({f1 * 100:.2f}%)"
)

print(
    f"ROC-AUC     : {roc_auc:.4f}"
    f" ({roc_auc * 100:.2f}%)"
)

print()
print("CONFUSION MATRIX")
print("-" * 70)

print(cm)

print()
print(
    f"TN = {tn}"
)

print(
    f"FP = {fp}"
)

print(
    f"FN = {fn}"
)

print(
    f"TP = {tp}"
)

# ============================================================
# SAVE RESULT
# ============================================================

result = {
    "Model": "EfficientNetV2",

    "Accuracy": float(accuracy),

    "Precision": float(precision),

    "Sensitivity": float(sensitivity),

    "Specificity": float(specificity),

    "F1-score": float(f1),

    "ROC-AUC": float(roc_auc),

    "TN": int(tn),

    "FP": int(fp),

    "FN": int(fn),

    "TP": int(tp),
}

result_df = pd.DataFrame(
    [result]
)

csv_file = (
    OUTPUT_DIR
    / "EfficientNetV2_test_results.csv"
)

json_file = (
    OUTPUT_DIR
    / "EfficientNetV2_test_results.json"
)

result_df.to_csv(
    csv_file,
    index=False
)

with open(
    json_file,
    "w"
) as f:

    json.dump(
        result,
        f,
        indent=4
    )

print()
print("=" * 70)
print("EVALUATION COMPLETE")
print("=" * 70)

print(
    f"CSV saved: {csv_file}"
)

print(
    f"JSON saved: {json_file}"
)