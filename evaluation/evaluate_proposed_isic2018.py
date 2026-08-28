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
    ROOT
    / "data"
    / "processed"
    / "ISIC2018"
    / "model_ready"
)

SPLIT_FILE = (
    ROOT
    / "data"
    / "processed"
    / "ISIC2018"
    / "metadata"
    / "dataset_split_isic2018.csv"
)

CHECKPOINT_DIR = (
    ROOT
    / "results"
    / "ISIC2018"
    / "checkpoints"
)

OUTPUT_DIR = (
    ROOT
    / "results"
    / "ISIC2018"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# MODEL
# ============================================================

MODEL_NAME = "ProposedModel"


# ============================================================
# START
# ============================================================

print("=" * 70)
print("ISIC 2018 - PROPOSED MODEL TEST EVALUATION")
print("=" * 70)


# ============================================================
# LOAD TEST SPLIT
# ============================================================

df = pd.read_csv(
    SPLIT_FILE
)

test_df = df[
    df["split"] == "test"
].copy()


print()
print("TEST DATASET")
print("-" * 70)

print(
    f"Total test samples : {len(test_df)}"
)

print(
    test_df["binary_label"]
    .value_counts()
    .sort_index()
)


# ============================================================
# LOAD TEST DATA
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
        np.load(
            path
        ).astype(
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

checkpoint = (
    CHECKPOINT_DIR
    / f"{MODEL_NAME}_best.keras"
)


print()
print("LOADING MODEL")
print("-" * 70)

print(
    f"Model: {checkpoint}"
)


if not checkpoint.exists():

    raise FileNotFoundError(
        f"Checkpoint not found: {checkpoint}"
    )


model = tf.keras.models.load_model(
    checkpoint
)


print()
print("Model loaded successfully.")


# ============================================================
# GENERATE PREDICTIONS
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
# PRINT RESULTS
# ============================================================

print()
print("=" * 70)
print("PROPOSED MODEL RESULTS")
print("=" * 70)

print()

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
# SAVE RESULTS
# ============================================================

result = {

    "Model": MODEL_NAME,

    "Accuracy": accuracy,

    "Precision": precision,

    "Sensitivity": sensitivity,

    "Specificity": specificity,

    "F1-score": f1,

    "ROC-AUC": roc_auc,

    "TN": int(tn),

    "FP": int(fp),

    "FN": int(fn),

    "TP": int(tp),

}


results_df = pd.DataFrame(
    [result]
)


results_csv = (
    OUTPUT_DIR
    / "ProposedModel_test_results.csv"
)

results_json = (
    OUTPUT_DIR
    / "ProposedModel_test_results.json"
)


results_df.to_csv(
    results_csv,
    index=False
)


with open(
    results_json,
    "w"
) as f:

    json.dump(
        [result],
        f,
        indent=4
    )


# ============================================================
# CLEANUP
# ============================================================

del model

tf.keras.backend.clear_session()


# ============================================================
# COMPLETE
# ============================================================

print()
print("=" * 70)
print("EVALUATION COMPLETE")
print("=" * 70)

print()

print(
    f"CSV saved: {results_csv}"
)

print(
    f"JSON saved: {results_json}"
)