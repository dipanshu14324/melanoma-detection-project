from pathlib import Path
import json

import numpy as np
import pandas as pd
import tensorflow as tf

from tensorflow.keras import layers, models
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
# CUSTOM SWIN TRANSFORMER LAYERS
# ============================================================

@tf.keras.utils.register_keras_serializable()
class PatchEmbedding(layers.Layer):

    def __init__(
        self,
        patch_size,
        embed_dim,
        **kwargs
    ):

        super().__init__(**kwargs)

        self.patch_size = patch_size
        self.embed_dim = embed_dim

        self.projection = layers.Conv2D(
            filters=embed_dim,
            kernel_size=patch_size,
            strides=patch_size,
            padding="valid"
        )

        self.flatten = layers.Reshape(
            (-1, embed_dim)
        )


    def call(self, inputs):

        x = self.projection(
            inputs
        )

        return self.flatten(
            x
        )


    def get_config(self):

        config = super().get_config()

        config.update({

            "patch_size": self.patch_size,

            "embed_dim": self.embed_dim,

        })

        return config


# ============================================================
# POSITION EMBEDDING
# ============================================================

@tf.keras.utils.register_keras_serializable()
class PositionEmbedding(layers.Layer):

    def __init__(
        self,
        num_patches,
        embed_dim,
        **kwargs
    ):

        super().__init__(**kwargs)

        self.num_patches = num_patches
        self.embed_dim = embed_dim

        self.position_embedding = (
            layers.Embedding(
                input_dim=num_patches,
                output_dim=embed_dim
            )
        )


    def call(self, inputs):

        positions = tf.range(
            start=0,
            limit=self.num_patches,
            delta=1
        )

        positions = self.position_embedding(
            positions
        )

        return inputs + positions


    def get_config(self):

        config = super().get_config()

        config.update({

            "num_patches": self.num_patches,

            "embed_dim": self.embed_dim,

        })

        return config


# ============================================================
# SWIN TRANSFORMER BLOCK
# ============================================================

@tf.keras.utils.register_keras_serializable()
class SwinTransformerBlock(
    layers.Layer
):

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

        self.norm1 = layers.LayerNormalization(
            epsilon=1e-6
        )

        self.attention = layers.MultiHeadAttention(
            num_heads=num_heads,
            key_dim=embed_dim // num_heads,
            dropout=dropout
        )

        self.norm2 = layers.LayerNormalization(
            epsilon=1e-6
        )

        self.mlp = models.Sequential([

            layers.Dense(
                mlp_dim,
                activation=tf.nn.gelu
            ),

            layers.Dropout(
                dropout
            ),

            layers.Dense(
                embed_dim
            ),

            layers.Dropout(
                dropout
            ),

        ])


    def call(
        self,
        inputs,
        training=None
    ):

        x = self.norm1(
            inputs
        )

        attention_output = (
            self.attention(
                x,
                x,
                training=training
            )
        )

        x = (
            inputs
            + attention_output
        )

        y = self.norm2(
            x
        )

        y = self.mlp(
            y,
            training=training
        )

        return x + y


    def get_config(self):

        config = super().get_config()

        config.update({

            "embed_dim": self.embed_dim,

            "num_heads": self.num_heads,

            "mlp_dim": self.mlp_dim,

            "dropout": self.dropout_rate,

        })

        return config


# ============================================================
# LOAD TEST DATA
# ============================================================

print("=" * 70)
print("ISIC 2018 - SWIN TRANSFORMER TEST EVALUATION")
print("=" * 70)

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
    test_df[
        "binary_label"
    ]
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
# LOAD SWIN TRANSFORMER
# ============================================================

checkpoint = (
    CHECKPOINT_DIR
    / "SwinTransformer_best.keras"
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
    checkpoint,

    custom_objects={

        "PatchEmbedding":
            PatchEmbedding,

        "PositionEmbedding":
            PositionEmbedding,

        "SwinTransformerBlock":
            SwinTransformerBlock,

    }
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


probabilities = (
    model.predict(
        X_test,
        batch_size=16,
        verbose=1
    )
    .reshape(-1)
)


predictions = (
    probabilities >= 0.5
).astype(
    int
)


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
    labels=[
        0,
        1
    ]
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
print("SWIN TRANSFORMER RESULTS")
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

    "Model":
        "SwinTransformer",

    "Accuracy":
        accuracy,

    "Precision":
        precision,

    "Sensitivity":
        sensitivity,

    "Specificity":
        specificity,

    "F1-score":
        f1,

    "ROC-AUC":
        roc_auc,

    "TN":
        int(tn),

    "FP":
        int(fp),

    "FN":
        int(fn),

    "TP":
        int(tp),

}


results_csv = (
    OUTPUT_DIR
    / "SwinTransformer_test_results.csv"
)

results_json = (
    OUTPUT_DIR
    / "SwinTransformer_test_results.json"
)


pd.DataFrame(
    [result]
).to_csv(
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