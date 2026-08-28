from pathlib import Path
import json
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

SPLIT_FILE = (
    ROOT
    / "data"
    / "processed"
    / "PH2"
    / "metadata"
    / "dataset_split_ph2.csv"
)

NPY_DIR = (
    ROOT
    / "data"
    / "processed"
    / "PH2"
    / "model_ready"
)

MODEL_PATH = (
    ROOT
    / "results"
    / "PH2"
    / "checkpoints"
    / "SwinTransformer_best.keras"
)

RESULTS_DIR = ROOT / "results" / "PH2"

CSV_OUTPUT = RESULTS_DIR / "SwinTransformer_test_results.csv"
JSON_OUTPUT = RESULTS_DIR / "SwinTransformer_test_results.json"

# ============================================================
# CUSTOM SWIN LAYERS
# ============================================================

@keras.utils.register_keras_serializable()
class PatchEmbedding(keras.layers.Layer):

    def __init__(self, patch_size=16, embed_dim=96, **kwargs):
        super().__init__(**kwargs)

        self.patch_size = patch_size
        self.embed_dim = embed_dim

        self.projection = keras.layers.Conv2D(
            embed_dim,
            kernel_size=patch_size,
            strides=patch_size,
            padding="valid"
        )

    def call(self, x):

        x = self.projection(x)

        shape = tf.shape(x)

        batch = shape[0]
        height = shape[1]
        width = shape[2]

        x = tf.reshape(
            x,
            [batch, height * width, self.embed_dim]
        )

        return x

    def get_config(self):
        config = super().get_config()

        config.update({
            "patch_size": self.patch_size,
            "embed_dim": self.embed_dim
        })

        return config


@keras.utils.register_keras_serializable()
class TransformerBlock(keras.layers.Layer):

    def __init__(
        self,
        embed_dim,
        num_heads,
        mlp_dim,
        dropout=0.1,
        **kwargs
    ):
        super().__init__(**kwargs)

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.mlp_dim = mlp_dim
        self.dropout_rate = dropout

        self.norm1 = keras.layers.LayerNormalization(
            epsilon=1e-6
        )

        self.attention = keras.layers.MultiHeadAttention(
            num_heads=num_heads,
            key_dim=embed_dim // num_heads,
            dropout=dropout
        )

        self.norm2 = keras.layers.LayerNormalization(
            epsilon=1e-6
        )

        self.mlp = keras.Sequential(
            [
                keras.layers.Dense(
                    mlp_dim,
                    activation=tf.nn.gelu
                ),
                keras.layers.Dropout(dropout),
                keras.layers.Dense(embed_dim),
                keras.layers.Dropout(dropout)
            ]
        )

    def call(self, x, training=False):

        x_norm = self.norm1(x)

        attention_output = self.attention(
            x_norm,
            x_norm,
            training=training
        )

        x = x + attention_output

        x = x + self.mlp(
            self.norm2(x),
            training=training
        )

        return x

    def get_config(self):

        config = super().get_config()

        config.update({
            "embed_dim": self.embed_dim,
            "num_heads": self.num_heads,
            "mlp_dim": self.mlp_dim,
            "dropout": self.dropout_rate
        })

        return config


# ============================================================
# START
# ============================================================

print("=" * 70)
print("PH2 - SWIN TRANSFORMER TEST EVALUATION")
print("=" * 70)

# ============================================================
# CHECK MODEL
# ============================================================

print()
print("CHECKING MODEL")
print("-" * 70)

print("Model path:", MODEL_PATH)
print("Model exists:", MODEL_PATH.exists())

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Swin Transformer model not found:\n{MODEL_PATH}"
    )

# ============================================================
# LOAD DATASET SPLIT
# ============================================================

print()
print("LOADING DATASET SPLIT")
print("-" * 70)

df = pd.read_csv(SPLIT_FILE)

test_df = df[
    df["split"].astype(str).str.lower() == "test"
].copy()

print("Test samples:", len(test_df))

print()
print("TEST CLASS DISTRIBUTION")
print(test_df["binary_class"].value_counts())

# ============================================================
# LOAD TEST DATA
# ============================================================

print()
print("LOADING TEST DATA")
print("-" * 70)

X_test = []
y_test = []

for _, row in test_df.iterrows():

    npy_path = NPY_DIR / f"{row['image']}.npy"

    if not npy_path.exists():
        raise FileNotFoundError(
            f"Missing test file: {npy_path}"
        )

    image = np.load(npy_path).astype(np.float32)

    X_test.append(image)
    y_test.append(int(row["binary_label"]))

X_test = np.array(X_test, dtype=np.float32)
y_test = np.array(y_test, dtype=np.int32)

print("Loaded test images:", len(X_test))
print("X_test shape:", X_test.shape)
print("y_test shape:", y_test.shape)

# ============================================================
# LOAD MODEL
# ============================================================

print()
print("LOADING SWIN TRANSFORMER")
print("-" * 70)

model = keras.models.load_model(
    MODEL_PATH,
    custom_objects={
        "PatchEmbedding": PatchEmbedding,
        "TransformerBlock": TransformerBlock
    },
    compile=False
)

print("Model loaded successfully.")

# ============================================================
# PREDICTIONS
# ============================================================

print()
print("GENERATING TEST PREDICTIONS")
print("-" * 70)

probabilities = model.predict(
    X_test,
    batch_size=16,
    verbose=1
).reshape(-1)

# ============================================================
# SWIN PROBABILITY DIAGNOSTIC
# ============================================================

print()
print("=" * 70)
print("SWIN PROBABILITY DIAGNOSTIC")
print("=" * 70)

print()
print("ALL PROBABILITIES:")
print(np.round(probabilities, 6))

print()
print("MELANOMA PROBABILITIES:")
print(np.round(probabilities[y_test == 1], 6))

print()
print("NON-MELANOMA PROBABILITIES:")
print(np.round(probabilities[y_test == 0], 6))

print()
print("MELANOMA MEAN:",
      float(probabilities[y_test == 1].mean()))

print("NON-MELANOMA MEAN:",
      float(probabilities[y_test == 0].mean()))

print("MIN:",
      float(probabilities.min()))

print("MAX:",
      float(probabilities.max()))

# ============================================================
# THRESHOLD ANALYSIS
# ============================================================

print()
print("=" * 70)
print("THRESHOLD ANALYSIS")
print("=" * 70)

for threshold in [
    0.30,
    0.35,
    0.40,
    0.45,
    0.50,
    0.55,
    0.60,
    0.65,
    0.70
]:

    pred = (
        probabilities >= threshold
    ).astype(int)

    cm = confusion_matrix(
        y_test,
        pred,
        labels=[0, 1]
    )

    tn_t, fp_t, fn_t, tp_t = cm.ravel()

    acc_t = accuracy_score(
        y_test,
        pred
    )

    sens_t = (
        tp_t / (tp_t + fn_t)
        if (tp_t + fn_t) > 0
        else 0
    )

    spec_t = (
        tn_t / (tn_t + fp_t)
        if (tn_t + fp_t) > 0
        else 0
    )

    prec_t = (
        tp_t / (tp_t + fp_t)
        if (tp_t + fp_t) > 0
        else 0
    )

    print(
        f"Threshold={threshold:.2f} | "
        f"Accuracy={acc_t:.3f} | "
        f"Precision={prec_t:.3f} | "
        f"Sensitivity={sens_t:.3f} | "
        f"Specificity={spec_t:.3f} | "
        f"Predicted_Melanoma={int(pred.sum())} | "
        f"CM={cm.tolist()}"
    )

# Use threshold selected from validation set
predictions = (
    probabilities >= 0.590
).astype(int)

# ============================================================
# METRICS
# ============================================================

print()
print("CALCULATING METRICS")
print("-" * 70)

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

tn, fp, fn, tp = confusion_matrix(
    y_test,
    predictions,
    labels=[0, 1]
).ravel()

specificity = (
    tn / (tn + fp)
    if (tn + fp) > 0
    else 0.0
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
# PRINT RESULTS
# ============================================================

print()
print("=" * 70)
print("SWIN TRANSFORMER - PH2 TEST RESULTS")
print("=" * 70)

print()
print(f"Accuracy     : {accuracy:.4f} ({accuracy * 100:.2f}%)")
print(f"Precision    : {precision:.4f} ({precision * 100:.2f}%)")
print(f"Sensitivity  : {sensitivity:.4f} ({sensitivity * 100:.2f}%)")
print(f"Specificity  : {specificity:.4f} ({specificity * 100:.2f}%)")
print(f"F1-score     : {f1:.4f} ({f1 * 100:.2f}%)")
print(f"ROC-AUC      : {roc_auc:.4f} ({roc_auc * 100:.2f}%)")

print()
print("CONFUSION MATRIX")
print(
    np.array([
        [tn, fp],
        [fn, tp]
    ])
)

print()
print("TN =", tn)
print("FP =", fp)
print("FN =", fn)
print("TP =", tp)

# ============================================================
# SAVE CSV
# ============================================================

result = {
    "Model": "SwinTransformer",
    "Accuracy": accuracy * 100,
    "Precision": precision * 100,
    "Sensitivity": sensitivity * 100,
    "Specificity": specificity * 100,
    "F1-Score": f1 * 100,
    "ROC-AUC": roc_auc * 100
}

pd.DataFrame([result]).to_csv(
    CSV_OUTPUT,
    index=False
)

# ============================================================
# SAVE JSON
# ============================================================

json_result = {
    "model": "SwinTransformer",
    "dataset": "PH2",
    "accuracy": float(accuracy),
    "precision": float(precision),
    "sensitivity": float(sensitivity),
    "specificity": float(specificity),
    "f1_score": float(f1),
    "roc_auc": float(roc_auc),
    "confusion_matrix": [
        [int(tn), int(fp)],
        [int(fn), int(tp)]
    ],
    "test_samples": int(len(y_test))
}

with open(
    JSON_OUTPUT,
    "w",
    encoding="utf-8"
) as f:
    json.dump(
        json_result,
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
print("CSV result :", CSV_OUTPUT)
print("JSON result:", JSON_OUTPUT)

print()
print("No training was performed.")
print("Best Swin Transformer checkpoint was evaluated.")