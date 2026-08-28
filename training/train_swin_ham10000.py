from pathlib import Path
import json
import numpy as np
import pandas as pd
import tensorflow as tf

from tensorflow.keras import layers, models
from sklearn.utils.class_weight import compute_class_weight


# ============================================================
# HAM10000 - LIGHTWEIGHT SWIN TRANSFORMER TRAINING
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

MODEL_READY_DIR = (
    ROOT / "data" / "processed" / "HAM10000" / "model_ready"
)

SPLIT_FILE = (
    ROOT
    / "data"
    / "processed"
    / "HAM10000"
    / "metadata"
    / "dataset_split_ham10000.csv"
)

OUTPUT_DIR = ROOT / "results" / "HAM10000"

CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# FAST CONFIGURATION
# ============================================================

IMG_SIZE = (224, 224)

BATCH_SIZE = 16

EPOCHS = 3

SEED = 42

# Lightweight Transformer configuration
PATCH_SIZE = 8

EMBED_DIM = 48

NUM_HEADS = 2

MLP_DIM = 96

DROPOUT_RATE = 0.10


# ============================================================
# OUTPUT FILES
# ============================================================

BEST_MODEL = CHECKPOINT_DIR / "SwinTransformer_best.keras"

LATEST_MODEL = CHECKPOINT_DIR / "SwinTransformer_latest.keras"

FINAL_MODEL = OUTPUT_DIR / "SwinTransformer_final.keras"

TRAINING_LOG = OUTPUT_DIR / "SwinTransformer_training_log.csv"

HISTORY_FILE = OUTPUT_DIR / "SwinTransformer_training_history.json"


print("=" * 70)
print("HAM10000 - LIGHTWEIGHT SWIN TRANSFORMER")
print("=" * 70)

print()
print("FAST TRAINING CONFIGURATION")
print("-" * 70)

print(f"Image size       : {IMG_SIZE}")
print(f"Batch size       : {BATCH_SIZE}")
print(f"Epochs           : {EPOCHS}")
print(f"Patch size       : {PATCH_SIZE}")
print(f"Embedding dim    : {EMBED_DIM}")
print(f"Attention heads  : {NUM_HEADS}")
print(f"MLP dimension    : {MLP_DIM}")


# ============================================================
# LOAD DATASET
# ============================================================

print()
print("LOADING DATASET SPLIT")
print("-" * 70)

df = pd.read_csv(SPLIT_FILE)

print(f"Total      : {len(df)}")
print(f"Train      : {len(df[df['split'] == 'train'])}")
print(f"Validation : {len(df[df['split'] == 'validation'])}")
print(f"Test       : {len(df[df['split'] == 'test'])}")


# ============================================================
# CHECK COLUMNS
# ============================================================

required_columns = [
    "image_id",
    "binary_label",
    "split"
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )


train_df = df[df["split"] == "train"].copy()

val_df = df[df["split"] == "validation"].copy()

test_df = df[df["split"] == "test"].copy()


# ============================================================
# CLASS DISTRIBUTION
# ============================================================

print()
print("CLASS DISTRIBUTION")
print("-" * 70)

print(train_df["binary_label"].value_counts())

print()
print("0 = Non-melanoma")
print("1 = Melanoma")


# ============================================================
# DATA GENERATOR
# ============================================================

print()
print("CREATING TF.DATA DATASETS")
print("-" * 70)


def data_generator(dataframe):

    for row in dataframe.itertuples(index=False):

        image_id = str(row.image_id)

        image_path = (
            MODEL_READY_DIR / f"{image_id}.npy"
        )

        if not image_path.exists():
            print(f"Missing image: {image_id}")
            continue

        try:

            image = np.load(
                image_path,
                allow_pickle=False
            )

            image = image.astype(np.float32)

            if image.shape != (224, 224, 3):

                raise ValueError(
                    f"Unexpected shape: {image.shape}"
                )

            label = np.float32(
                row.binary_label
            )

            yield image, label

        except Exception as e:

            print(
                f"Failed {image_id}: {e}"
            )


output_signature = (
    tf.TensorSpec(
        shape=(224, 224, 3),
        dtype=tf.float32
    ),

    tf.TensorSpec(
        shape=(),
        dtype=tf.float32
    )
)


train_dataset = tf.data.Dataset.from_generator(
    lambda: data_generator(train_df),
    output_signature=output_signature
)

val_dataset = tf.data.Dataset.from_generator(
    lambda: data_generator(val_df),
    output_signature=output_signature
)


train_dataset = (
    train_dataset
    .shuffle(
        1000,
        seed=SEED,
        reshuffle_each_iteration=True
    )
    .batch(BATCH_SIZE)
    .prefetch(tf.data.AUTOTUNE)
)


val_dataset = (
    val_dataset
    .batch(BATCH_SIZE)
    .prefetch(tf.data.AUTOTUNE)
)


# ============================================================
# CLASS WEIGHTS
# ============================================================

print()
print("CALCULATING CLASS WEIGHTS")
print("-" * 70)

classes = np.array([0, 1])

class_weights_array = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=train_df["binary_label"].values
)

class_weights = {
    int(cls): float(weight)
    for cls, weight in zip(
        classes,
        class_weights_array
    )
}

print(
    f"Class weight 0 : {class_weights[0]:.4f}"
)

print(
    f"Class weight 1 : {class_weights[1]:.4f}"
)


# ============================================================
# PATCH EMBEDDING
# ============================================================

@tf.keras.utils.register_keras_serializable(
    package="HAM10000"
)
class PatchEmbedding(layers.Layer):

    def __init__(
        self,
        embed_dim,
        patch_size,
        **kwargs
    ):

        super().__init__(**kwargs)

        self.embed_dim = embed_dim

        self.patch_size = patch_size

        self.projection = layers.Conv2D(
            filters=embed_dim,
            kernel_size=patch_size,
            strides=patch_size,
            padding="valid"
        )

    def call(self, inputs):

        x = self.projection(inputs)

        batch_size = tf.shape(x)[0]

        height = tf.shape(x)[1]

        width = tf.shape(x)[2]

        x = tf.reshape(
            x,
            [
                batch_size,
                height * width,
                self.embed_dim
            ]
        )

        return x

    def get_config(self):

        config = super().get_config()

        config.update({
            "embed_dim": self.embed_dim,
            "patch_size": self.patch_size
        })

        return config


# ============================================================
# LIGHTWEIGHT SWIN-STYLE BLOCK
# ============================================================

@tf.keras.utils.register_keras_serializable(
    package="HAM10000"
)
class LightweightSwinBlock(layers.Layer):

    def __init__(
        self,
        embed_dim,
        num_heads,
        mlp_dim,
        dropout_rate=0.1,
        **kwargs
    ):

        super().__init__(**kwargs)

        self.embed_dim = embed_dim

        self.num_heads = num_heads

        self.mlp_dim = mlp_dim

        self.dropout_rate = dropout_rate

        self.norm1 = layers.LayerNormalization(
            epsilon=1e-5
        )

        self.attention = layers.MultiHeadAttention(
            num_heads=num_heads,
            key_dim=embed_dim // num_heads,
            dropout=dropout_rate
        )

        self.dropout1 = layers.Dropout(
            dropout_rate
        )

        self.norm2 = layers.LayerNormalization(
            epsilon=1e-5
        )

        self.mlp = models.Sequential([
            layers.Dense(
                mlp_dim,
                activation=tf.nn.gelu
            ),

            layers.Dropout(
                dropout_rate
            ),

            layers.Dense(
                embed_dim
            ),

            layers.Dropout(
                dropout_rate
            )
        ])

    def call(
        self,
        inputs,
        training=False
    ):

        x = self.norm1(inputs)

        attention_output = self.attention(
            x,
            x,
            training=training
        )

        x = (
            inputs
            + self.dropout1(
                attention_output,
                training=training
            )
        )

        y = self.norm2(x)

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
            "dropout_rate": self.dropout_rate
        })

        return config


# ============================================================
# BUILD LIGHTWEIGHT SWIN
# ============================================================

print()
print("BUILDING LIGHTWEIGHT SWIN TRANSFORMER")
print("-" * 70)


inputs = layers.Input(
    shape=(224, 224, 3)
)


# ------------------------------------------------------------
# Patch embedding
# ------------------------------------------------------------

x = PatchEmbedding(
    embed_dim=EMBED_DIM,
    patch_size=PATCH_SIZE
)(inputs)


# 224 / 8 = 28
# 28 x 28 = 784 patches

NUM_PATCHES = (
    224 // PATCH_SIZE
) ** 2


# ------------------------------------------------------------
# Positional embedding
# ------------------------------------------------------------

position_embedding = layers.Embedding(
    input_dim=NUM_PATCHES,
    output_dim=EMBED_DIM
)


positions = tf.range(
    start=0,
    limit=NUM_PATCHES,
    delta=1
)


x = x + position_embedding(
    positions
)


# ------------------------------------------------------------
# ONLY ONE TRANSFORMER BLOCK
# ------------------------------------------------------------

x = LightweightSwinBlock(
    embed_dim=EMBED_DIM,
    num_heads=NUM_HEADS,
    mlp_dim=MLP_DIM,
    dropout_rate=DROPOUT_RATE
)(x)


# ------------------------------------------------------------
# Classification head
# ------------------------------------------------------------

x = layers.LayerNormalization(
    epsilon=1e-5
)(x)


x = layers.GlobalAveragePooling1D()(x)


x = layers.Dropout(
    0.30
)(x)


outputs = layers.Dense(
    1,
    activation="sigmoid"
)(x)


model = models.Model(
    inputs,
    outputs,
    name="LightweightSwinTransformer_HAM10000"
)


# ============================================================
# COMPILE
# ============================================================

model.compile(

    optimizer=tf.keras.optimizers.Adam(
        learning_rate=1e-4
    ),

    loss="binary_crossentropy",

    metrics=[

        tf.keras.metrics.BinaryAccuracy(
            name="accuracy"
        ),

        tf.keras.metrics.Precision(
            name="precision"
        ),

        tf.keras.metrics.Recall(
            name="sensitivity"
        ),

        tf.keras.metrics.AUC(
            name="roc_auc"
        )
    ]
)


model.summary()


# ============================================================
# CALLBACKS
# ============================================================

print()
print("CREATING CALLBACKS")
print("-" * 70)


checkpoint_callback = tf.keras.callbacks.ModelCheckpoint(

    filepath=str(BEST_MODEL),

    monitor="val_roc_auc",

    mode="max",

    save_best_only=True,

    verbose=1
)


latest_checkpoint = tf.keras.callbacks.ModelCheckpoint(

    filepath=str(LATEST_MODEL),

    save_best_only=False,

    verbose=0
)


csv_logger = tf.keras.callbacks.CSVLogger(

    str(TRAINING_LOG),

    append=True
)


early_stopping = tf.keras.callbacks.EarlyStopping(

    monitor="val_roc_auc",

    mode="max",

    patience=2,

    restore_best_weights=True,

    verbose=1
)


# ============================================================
# TRAINING
# ============================================================

print()
print("=" * 70)
print("STARTING LIGHTWEIGHT SWIN TRANSFORMER TRAINING")
print("=" * 70)

print()
print(f"Epoch limit: {EPOCHS}")

print("Class weighting: ENABLED")

print("Fast architecture: ENABLED")


history = model.fit(

    train_dataset,

    validation_data=val_dataset,

    epochs=EPOCHS,

    class_weight=class_weights,

    callbacks=[
        checkpoint_callback,
        latest_checkpoint,
        csv_logger,
        early_stopping
    ],

    verbose=1
)


# ============================================================
# SAVE FINAL MODEL
# ============================================================

model.save(
    FINAL_MODEL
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
    HISTORY_FILE,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        history_data,
        f,
        indent=4
    )


# ============================================================
# COMPLETE
# ============================================================

print()
print("=" * 70)
print("LIGHTWEIGHT SWIN TRAINING COMPLETE")
print("=" * 70)

print()

print(
    f"Best checkpoint  : {BEST_MODEL}"
)

print(
    f"Latest checkpoint: {LATEST_MODEL}"
)

print(
    f"Final model      : {FINAL_MODEL}"
)

print(
    f"Training log     : {TRAINING_LOG}"
)

print(
    f"Training history : {HISTORY_FILE}"
)

print()

print("Class weighting was used.")

print(
    f"Epoch limit was {EPOCHS}."
)