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
# MODELS
# ============================================================

MODELS = [
    "ResNet101",
    "EfficientNetV2",
    "ConvNeXt",
]


# ============================================================
# LOAD TEST DATA
# ============================================================

print("=" * 70)
print("ISIC 2018 - FINAL TEST SET EVALUATION")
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
# LOAD ARRAYS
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
# EVALUATE MODELS
# ============================================================

results = []


for model_name in MODELS:

    print()
    print("=" * 70)
    print(f"EVALUATING: {model_name}")
    print("=" * 70)

    checkpoint = (
        CHECKPOINT_DIR
        / f"{model_name}_best.keras"
    )

    if not checkpoint.exists():

        print(
            f"Checkpoint not found: {checkpoint}"
        )

        continue


    print(
        f"Loading: {checkpoint}"
    )


    model = tf.keras.models.load_model(
        checkpoint
    )


    # --------------------------------------------------------
    # PREDICTIONS
    # --------------------------------------------------------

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


    # --------------------------------------------------------
    # METRICS
    # --------------------------------------------------------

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


    # --------------------------------------------------------
    # CONFUSION MATRIX
    # --------------------------------------------------------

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


    # --------------------------------------------------------
    # PRINT RESULTS
    # --------------------------------------------------------

    print()
    print("RESULTS")
    print("-" * 70)

    print(
        f"Accuracy    : {accuracy:.4f}"
    )

    print(
        f"Precision   : {precision:.4f}"
    )

    print(
        f"Sensitivity : {sensitivity:.4f}"
    )

    print(
        f"Specificity : {specificity:.4f}"
    )

    print(
        f"F1-score    : {f1:.4f}"
    )

    print(
        f"ROC-AUC     : {roc_auc:.4f}"
    )

    print()
    print("CONFUSION MATRIX")
    print("-" * 70)

    print(cm)

    print()
    print(
        f"TN={tn}, FP={fp}, FN={fn}, TP={tp}"
    )


    # --------------------------------------------------------
    # STORE RESULTS
    # --------------------------------------------------------

    results.append({

        "Model": model_name,

        "Accuracy": accuracy,

        "Precision": precision,

        "Sensitivity": sensitivity,

        "Specificity": specificity,

        "F1-score": f1,

        "ROC-AUC": roc_auc,

        "TN": tn,

        "FP": fp,

        "FN": fn,

        "TP": tp,

    })


    # --------------------------------------------------------
    # CLEANUP
    # --------------------------------------------------------

    del model

    tf.keras.backend.clear_session()


# ============================================================
# RESULTS DATAFRAME
# ============================================================

results_df = pd.DataFrame(
    results
)


print()
print("=" * 70)
print("FINAL DATASET 1 RESULTS")
print("=" * 70)

print()

if not results_df.empty:

    display_df = results_df.copy()

    metric_columns = [
        "Accuracy",
        "Precision",
        "Sensitivity",
        "Specificity",
        "F1-score",
        "ROC-AUC",
    ]

    display_df[
        metric_columns
    ] = (
        display_df[
            metric_columns
        ] * 100
    ).round(2)


    print(
        display_df.to_string(
            index=False
        )
    )


# ============================================================
# SAVE RESULTS
# ============================================================

results_csv = (
    OUTPUT_DIR
    / "ISIC2018_test_results.csv"
)

results_json = (
    OUTPUT_DIR
    / "ISIC2018_test_results.json"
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
        results,
        f,
        indent=4
    )


print()
print("=" * 70)
print("EVALUATION COMPLETE")
print("=" * 70)

print()
print(
    f"CSV saved to: {results_csv}"
)

print(
    f"JSON saved to: {results_json}"
)