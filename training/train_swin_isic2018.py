from pathlib import Path
import json

import numpy as np
import pandas as pd
import tensorflow as tf

from tensorflow.keras import layers, models
from sklearn.utils.class_weight import compute_class_weight


# ============================================================
# ISIC 2018 - SWIN TRANSFORMER TRAINING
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

OUTPUT_DIR = (
    ROOT
    / "results"
    / "ISIC2018"
)

CHECKPOINT_DIR = (
    OUTPUT_DIR
    / "checkpoints"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

CHECKPOINT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# CONFIGURATION
# ============================================================

IMG_SIZE = 224
PATCH_SIZE = 16
NUM_PATCHES = (IMG_SIZE // PATCH_SIZE) ** 2

EMBED_DIM = 96
NUM_HEADS = 4
MLP_DIM = 192

BATCH_SIZE = 16
EPOCHS = 10

MODEL_NAME = "SwinTransformer"


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 70)
print("ISIC 2018 - SWIN TRANSFORMER TRAINING")
print("=" * 70)

df = pd.read_csv(SPLIT_FILE)

train_df = df[
    df["split"] == "train"
].copy()

val_df = df[
    df["split"] == "validation"
].copy()

print()
print("DATASET")
print("-" * 70)

print(f"Total      : {len(df)}")
print(f"Train      : {len(train_df)}")
print(f"Validation : {len(val_df)}")


# ============================================================
# LOAD ARRAYS
# ============================================================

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


def make_dataset(dataframe):

    X = []
    y = []

    for image_id, label in zip(
        dataframe["image"],
        dataframe["binary_label"]
    ):

        X.append(
            load_array(
                str(image_id)
            )
        )

        y.append(
            float(label)
        )

    return (
        np.asarray(
            X,
            dtype=np.float32
        ),
        np.asarray(
            y,
            dtype=np.float32
        )
    )


print()
print("LOADING TRAINING DATA")
print("-" * 70)

X_train, y_train = make_dataset(
    train_df
)

print(
    f"X_train shape: {X_train.shape}"
)


print()
print("LOADING VALIDATION DATA")
print("-" * 70)

X_val, y_val = make_dataset(
    val_df
)

print(
    f"X_val shape: {X_val.shape}"
)


# ============================================================
# CLASS WEIGHTS
# ============================================================

classes = np.unique(
    y_train
)

weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=y_train
)

class_weights = {
    int(cls): float(weight)
    for cls, weight in zip(
        classes,
        weights
    )
}

print()
print("CLASS WEIGHTS")
print("-" * 70)

for cls, weight in class_weights.items():

    print(
        f"Class {cls}: {weight:.4f}"
    )


# ============================================================
# PATCH EXTRACTION
# ============================================================

class PatchEmbedding(layers.Layer):

    def __init__(
        self,
        patch_size,
        embed_dim
    ):

        super().__init__()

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


# ============================================================
# POSITION EMBEDDING
# ============================================================

class PositionEmbedding(layers.Layer):

    def __init__(
        self,
        num_patches,
        embed_dim
    ):

        super().__init__()

        self.position_embedding = (
            layers.Embedding(
                input_dim=num_patches,
                output_dim=embed_dim
            )
        )

        self.num_patches = (
            num_patches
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


# ============================================================
# SWIN-STYLE TRANSFORMER BLOCK
# ============================================================

class SwinTransformerBlock(
    layers.Layer
):

    def __init__(
        self,
        embed_dim,
        num_heads,
        mlp_dim,
        dropout=0.1
    ):

        super().__init__()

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


# ============================================================
# MODEL BUILDER
# ============================================================

def build_swin_model():

    inputs = layers.Input(
        shape=(
            IMG_SIZE,
            IMG_SIZE,
            3
        )
    )

    x = PatchEmbedding(
        PATCH_SIZE,
        EMBED_DIM
    )(inputs)

    x = PositionEmbedding(
        NUM_PATCHES,
        EMBED_DIM
    )(x)

    x = SwinTransformerBlock(
        EMBED_DIM,
        NUM_HEADS,
        MLP_DIM
    )(x)

    x = SwinTransformerBlock(
        EMBED_DIM,
        NUM_HEADS,
        MLP_DIM
    )(x)

    x = layers.LayerNormalization(
        epsilon=1e-6
    )(x)

    x = layers.GlobalAveragePooling1D()(
        x
    )

    x = layers.Dropout(
        0.3
    )(x)

    outputs = layers.Dense(
        1,
        activation="sigmoid"
    )(x)

    model = models.Model(
        inputs,
        outputs
    )

    model.compile(

        optimizer=tf.keras.optimizers.Adam(
            learning_rate=1e-4
        ),

        loss="binary_crossentropy",

        metrics=[

            "accuracy",

            tf.keras.metrics.Precision(
                name="precision"
            ),

            tf.keras.metrics.Recall(
                name="sensitivity"
            ),

            tf.keras.metrics.AUC(
                name="roc_auc"
            ),

        ]
    )

    return model


# ============================================================
# CREATE MODEL
# ============================================================

print()
print("BUILDING SWIN TRANSFORMER")
print("-" * 70)

model = build_swin_model()

model.summary()


# ============================================================
# CHECKPOINTS
# ============================================================

best_checkpoint = (
    CHECKPOINT_DIR
    / f"{MODEL_NAME}_best.keras"
)

latest_checkpoint = (
    CHECKPOINT_DIR
    / f"{MODEL_NAME}_latest.keras"
)

history_file = (
    CHECKPOINT_DIR
    / f"{MODEL_NAME}_history.json"
)


# ============================================================
# CALLBACKS
# ============================================================

callbacks = [

    tf.keras.callbacks.ModelCheckpoint(

        filepath=str(
            best_checkpoint
        ),

        monitor="val_roc_auc",

        mode="max",

        save_best_only=True,

        verbose=1

    ),

    tf.keras.callbacks.ModelCheckpoint(

        filepath=str(
            latest_checkpoint
        ),

        save_best_only=False,

        save_freq="epoch",

        verbose=0

    ),

    tf.keras.callbacks.EarlyStopping(

        monitor="val_roc_auc",

        mode="max",

        patience=3,

        restore_best_weights=True,

        verbose=1

    ),

]


# ============================================================
# TRAIN
# ============================================================

print()
print("=" * 70)
print("STARTING TRAINING")
print("=" * 70)

history = model.fit(

    X_train,

    y_train,

    validation_data=(
        X_val,
        y_val
    ),

    epochs=EPOCHS,

    batch_size=BATCH_SIZE,

    shuffle=True,

    class_weight=class_weights,

    callbacks=callbacks,

    verbose=1

)


# ============================================================
# SAVE HISTORY
# ============================================================

history_data = {

    key: [
        float(value)
        for value in values
    ]

    for key, values
    in history.history.items()

}

with open(
    history_file,
    "w"
) as f:

    json.dump(
        history_data,
        f,
        indent=4
    )


# ============================================================
# SAVE FINAL MODEL
# ============================================================

final_model = (
    OUTPUT_DIR
    / f"{MODEL_NAME}_final.keras"
)

model.save(
    final_model
)


# ============================================================
# COMPLETE
# ============================================================

print()
print("=" * 70)
print("SWIN TRANSFORMER TRAINING COMPLETE")
print("=" * 70)

print(
    f"Best checkpoint  : {best_checkpoint}"
)

print(
    f"Latest checkpoint: {latest_checkpoint}"
)

print(
    f"Final model      : {final_model}"
)