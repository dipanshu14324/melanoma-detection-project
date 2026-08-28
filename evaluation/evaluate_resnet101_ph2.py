from pathlib import Path
import json

import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)


# ============================================================
# PH2 - RESNET101 TEST EVALUATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = (
    ROOT
    / "results"
    / "PH2"
    / "checkpoints"
    / "ResNet101_best.keras"
)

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

OUTPUT_DIR = (
    ROOT
    / "results"
    / "PH2"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# START
# ============================================================

print("=" * 70)
print("PH2 - RESNET101 TEST EVALUATION")
print("=" * 70)


# ============================================================
# CHECK MODEL
# ============================================================

print()
print("CHECKING MODEL")
print("-" * 70)

print(
    f"Model path: {MODEL_PATH}"
)

print(
    f"Model exists: {MODEL_PATH.exists()}"
)

if not MODEL_PATH.exists():

    raise FileNotFoundError(
        f"Model not found: {MODEL_PATH}"
    )


# ============================================================
# LOAD DATASET SPLIT
# ============================================================

print()
print("LOADING DATASET SPLIT")
print("-" * 70)

df = pd.read_csv(SPLIT_FILE)

test_df = df[
    df["split"] == "test"
].copy()

print(
    f"Test samples: {len(test_df)}"
)


# ============================================================
# TEST CLASS DISTRIBUTION
# ============================================================

print()
print("TEST CLASS DISTRIBUTION")

print(
    test_df["binary_class"]
    .value_counts()
)


# ============================================================
# LOAD TEST DATA
# ============================================================

print()
print("LOADING TEST DATA")
print("-" * 70)


def load_array(image_id):

    path = (
        MODEL_READY_DIR
        / f"{image_id}.npy"
    )

    return np.load(
        path
    ).astype(
        np.float32
    )


X_test = []

y_test = []


for image_id, label in zip(
    test_df["image"],
    test_df["binary_label"]
):

    X_test.append(
        load_array(
            str(image_id)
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
print("LOADING RESNET101")
print("-" * 70)


model = tf.keras.models.load_model(
    MODEL_PATH
)

print(
    "Model loaded successfully."
)


# ============================================================
# PREDICTIONS
# ============================================================

print()
print("GENERATING TEST PREDICTIONS")
print("-" * 70)


y_prob = model.predict(
    X_test,
    batch_size=32,
    verbose=1
).ravel()


# Convert probabilities to binary predictions

y_pred = (
    y_prob >= 0.5
).astype(int)


# ============================================================
# CALCULATE METRICS
# ============================================================

print()
print("CALCULATING METRICS")
print("-" * 70)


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

tn, fp, fn, tp = cm.ravel()


specificity = (
    tn / (tn + fp)
    if (tn + fp) > 0
    else 0
)


# ============================================================
# PRINT RESULTS
# ============================================================

print()
print("=" * 70)
print("RESNET101 - PH2 TEST RESULTS")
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


# ============================================================
# CONFUSION MATRIX
# ============================================================

print()
print("CONFUSION MATRIX")

print(cm)

print()

print(f"TN = {tn}")
print(f"FP = {fp}")
print(f"FN = {fn}")
print(f"TP = {tp}")


# ============================================================
# SAVE CSV
# ============================================================

csv_output = (
    OUTPUT_DIR
    / "ResNet101_test_results.csv"
)


results_df = pd.DataFrame({

    "Model": ["ResNet101"],

    "Accuracy": [
        accuracy * 100
    ],

    "Precision": [
        precision * 100
    ],

    "Sensitivity": [
        sensitivity * 100
    ],

    "Specificity": [
        specificity * 100
    ],

    "F1-Score": [
        f1 * 100
    ],

    "ROC-AUC": [
        roc_auc * 100
    ]

})


results_df.to_csv(
    csv_output,
    index=False
)


# ============================================================
# SAVE JSON
# ============================================================

json_output = (
    OUTPUT_DIR
    / "ResNet101_test_results.json"
)


results_json = {

    "model": "ResNet101",

    "dataset": "PH2",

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

    "confusion_matrix": [
        [
            int(tn),
            int(fp)
        ],
        [
            int(fn),
            int(tp)
        ]
    ],

    "TN": int(tn),
    "FP": int(fp),
    "FN": int(fn),
    "TP": int(tp)

}


with open(
    json_output,
    "w"
) as f:

    json.dump(
        results_json,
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
    f"CSV result : {csv_output}"
)

print(
    f"JSON result: {json_output}"
)

print()
print("No training was performed.")
print("Best ResNet101 checkpoint was evaluated.")