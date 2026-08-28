from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.utils.class_weight import compute_class_weight

# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

SPLIT_FILE = ROOT / "data" / "processed" / "PH2" / "metadata" / "dataset_split_ph2.csv"
MODEL_DIR = ROOT / "results" / "PH2"
CHECKPOINT_DIR = MODEL_DIR / "checkpoints"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

BEST_MODEL = CHECKPOINT_DIR / "SwinTransformer_best.keras"
LATEST_MODEL = CHECKPOINT_DIR / "SwinTransformer_latest.keras"
FINAL_MODEL = MODEL_DIR / "SwinTransformer_final.keras"
HISTORY_FILE = MODEL_DIR / "SwinTransformer_training_history.csv"

# ============================================================
# SETTINGS
# ============================================================

IMG_SIZE = 224
BATCH_SIZE = 16
EPOCHS = 10
SEED = 42

np.random.seed(SEED)
tf.random.set_seed(SEED)

print("=" * 70)
print("PH2 DATASET - SWIN TRANSFORMER TRAINING")
print("=" * 70)

# ============================================================
# LOAD SPLIT
# ============================================================

df = pd.read_csv(SPLIT_FILE)

print()
print("Total samples:", len(df))
print()
print("Class distribution:")
print(df["binary_class"].value_counts())

# ============================================================
# LOAD NPY DATA
# ============================================================

NPY_DIR = ROOT / "data" / "processed" / "PH2" / "model_ready"


def load_data(split_name):

    subset = df[df["split"] == split_name].copy()

    X = []
    y = []

    for _, row in subset.iterrows():

        npy_path = NPY_DIR / f"{row['image']}.npy"

        if not npy_path.exists():
            raise FileNotFoundError(f"Missing file: {npy_path}")

        img = np.load(npy_path)

        # Ensure float32
        img = img.astype(np.float32)

        X.append(img)
        y.append(int(row["binary_label"]))

    return np.array(X, dtype=np.float32), np.array(y, dtype=np.int32)


print()
print("=" * 70)
print("LOADING DATA")
print("=" * 70)

X_train, y_train = load_data("train")
X_val, y_val = load_data("validation")

print()
print("X_train:", X_train.shape)
print("y_train:", y_train.shape)

print("X_val:", X_val.shape)
print("y_val:", y_val.shape)

# ============================================================
# CLASS WEIGHTS
# ============================================================

classes = np.unique(y_train)

weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=y_train
)

class_weight = dict(zip(classes, weights))

print()
print("CLASS WEIGHTS")
print(class_weight)

# ============================================================
# DATA AUGMENTATION
# ============================================================

augmentation = keras.Sequential(
    [
        layers.RandomFlip("horizontal_and_vertical"),
        layers.RandomRotation(0.08),
        layers.RandomZoom(0.10),
    ],
    name="augmentation"
)

# ============================================================
# SWIN-LIKE TRANSFORMER
# ============================================================

class PatchEmbedding(layers.Layer):

    def __init__(self, patch_size=16, embed_dim=96, **kwargs):

        super().__init__(**kwargs)

        self.patch_size = patch_size
        self.embed_dim = embed_dim

        self.projection = layers.Conv2D(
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


class TransformerBlock(layers.Layer):

    def __init__(
        self,
        embed_dim,
        num_heads,
        mlp_dim,
        dropout=0.1,
        **kwargs
    ):

        super().__init__(**kwargs)

        self.norm1 = layers.LayerNormalization(epsilon=1e-6)

        self.attention = layers.MultiHeadAttention(
            num_heads=num_heads,
            key_dim=embed_dim // num_heads,
            dropout=dropout
        )

        self.norm2 = layers.LayerNormalization(epsilon=1e-6)

        self.mlp = keras.Sequential(
            [
                layers.Dense(mlp_dim, activation=tf.nn.gelu),
                layers.Dropout(dropout),
                layers.Dense(embed_dim),
                layers.Dropout(dropout)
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


def build_swin_model():

    inputs = keras.Input(
        shape=(IMG_SIZE, IMG_SIZE, 3),
        name="image"
    )

    x = augmentation(inputs)

    # Patch embedding
    x = PatchEmbedding(
        patch_size=16,
        embed_dim=96,
        name="patch_embedding"
    )(x)

    # Transformer blocks
    x = TransformerBlock(
        embed_dim=96,
        num_heads=4,
        mlp_dim=192,
        dropout=0.1,
        name="transformer_block_1"
    )(x)

    x = TransformerBlock(
        embed_dim=96,
        num_heads=4,
        mlp_dim=192,
        dropout=0.1,
        name="transformer_block_2"
    )(x)

    x = layers.LayerNormalization(epsilon=1e-6)(x)

    x = layers.GlobalAveragePooling1D()(x)

    x = layers.Dropout(0.3)(x)

    x = layers.Dense(
        64,
        activation="relu"
    )(x)

    x = layers.Dropout(0.3)(x)

    outputs = layers.Dense(
        1,
        activation="sigmoid",
        name="melanoma_probability"
    )(x)

    return keras.Model(
        inputs,
        outputs,
        name="SwinTransformer_PH2"
    )


print()
print("=" * 70)
print("BUILDING SWIN TRANSFORMER")
print("=" * 70)

model = build_swin_model()

model.summary()

# ============================================================
# METRICS
# ============================================================

metrics = [
    keras.metrics.BinaryAccuracy(
        name="accuracy"
    ),

    keras.metrics.Precision(
        name="precision"
    ),

    keras.metrics.AUC(
        name="roc_auc"
    ),

    keras.metrics.Recall(
        name="sensitivity"
    )
]

# ============================================================
# COMPILE
# ============================================================

model.compile(
    optimizer=keras.optimizers.AdamW(
        learning_rate=1e-4,
        weight_decay=1e-4
    ),

    loss=keras.losses.BinaryCrossentropy(),

    metrics=metrics
)

# ============================================================
# CALLBACKS
# ============================================================

callbacks = [

    keras.callbacks.ModelCheckpoint(
        filepath=str(BEST_MODEL),
        monitor="val_roc_auc",
        mode="max",
        save_best_only=True,
        verbose=1
    ),

    keras.callbacks.ModelCheckpoint(
        filepath=str(LATEST_MODEL),
        save_best_only=False,
        verbose=0
    ),

    keras.callbacks.EarlyStopping(
        monitor="val_roc_auc",
        mode="max",
        patience=3,
        restore_best_weights=True,
        verbose=1
    ),

    keras.callbacks.ReduceLROnPlateau(
        monitor="val_roc_auc",
        mode="max",
        factor=0.5,
        patience=2,
        min_lr=1e-6,
        verbose=1
    ),

    keras.callbacks.CSVLogger(
        str(HISTORY_FILE)
    )
]

# ============================================================
# TRAIN
# ============================================================

print()
print("=" * 70)
print("STARTING SWIN TRANSFORMER TRAINING")
print("=" * 70)

print()
print("Epoch limit:", EPOCHS)
print("Class weighting: ENABLED")
print("Training augmentation: ENABLED")

history = model.fit(
    X_train,
    y_train,

    validation_data=(
        X_val,
        y_val
    ),

    epochs=EPOCHS,

    batch_size=BATCH_SIZE,

    class_weight=class_weight,

    callbacks=callbacks,

    shuffle=True,

    verbose=1
)

# ============================================================
# SAVE FINAL MODEL
# ============================================================

model.save(FINAL_MODEL)

print()
print("=" * 70)
print("SWIN TRANSFORMER PH2 TRAINING COMPLETE")
print("=" * 70)

print()
print("Best checkpoint  :", BEST_MODEL)
print("Latest checkpoint:", LATEST_MODEL)
print("Final model      :", FINAL_MODEL)
print("Training history :", HISTORY_FILE)

print()
print("Class weighting was used.")
print("Training augmentation was used.")
print("Done.")