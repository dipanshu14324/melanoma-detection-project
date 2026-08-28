from pathlib import Path
import json
import numpy as np
import pandas as pd
import tensorflow as tf

from tensorflow.keras import layers, models
from tensorflow.keras.applications import ResNet101
from sklearn.utils.class_weight import compute_class_weight


# ============================================================
# HAM10000 - RESNET101 TRAINING
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

MODEL_READY_DIR = (
    ROOT
    / "data"
    / "processed"
    / "HAM10000"
    / "model_ready"
)

SPLIT_FILE = (
    ROOT
    / "data"
    / "processed"
    / "HAM10000"
    / "metadata"
    / "dataset_split_ham10000.csv"
)

OUTPUT_DIR = (
    ROOT
    / "results"
    / "HAM10000"
)

CHECKPOINT_DIR = (
    OUTPUT_DIR
    / "checkpoints"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# CONFIGURATION
# ============================================================

IMG_SIZE = (224, 224)
BATCH_SIZE = 16
EPOCHS = 5

MODEL_NAME = "ResNet101"


# ============================================================
# PRINT HEADER
# ============================================================

print("=" * 70)
print("HAM10000 - RESNET101 TRAINING")
print("=" * 70)


# ============================================================
# LOAD DATASET SPLIT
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
# DETECT IMAGE COLUMN
# ============================================================

possible_image_columns = [
    "image_id",
    "image"
]

image_column = None

for col in possible_image_columns:
    if col in df.columns:
        image_column = col
        break

if image_column is None:
    raise ValueError(
        f"No image column found. Available columns: {list(df.columns)}"
    )

print()
print(f"Using image column: {image_column}")


# ============================================================
# REQUIRED COLUMNS
# ============================================================

required_columns = [
    image_column,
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


# ============================================================
# CREATE SPLITS
# ============================================================

train_df = df[
    df["split"] == "train"
].copy()

val_df = df[
    df["split"] == "validation"
].copy()

test_df = df[
    df["split"] == "test"
].copy()


# ============================================================
# CLASS DISTRIBUTION
# ============================================================

print()
print("CLASS DISTRIBUTION")
print("-" * 70)

print(
    train_df["binary_label"].value_counts()
)

print()
print("0 = Non-melanoma")
print("1 = Melanoma")


# ============================================================
# IMAGE LOADER
# ============================================================

def load_image(image_id):

    image_id = str(image_id)

    path = (
        MODEL_READY_DIR
        / f"{image_id}.npy"
    )

    if not path.exists():
        raise FileNotFoundError(
            f"Missing image: {path}"
        )

    image = np.load(
        path,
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
            f"Unexpected image shape for "
            f"{image_id}: {image.shape}"
        )

    return image


# ============================================================
# DATA GENERATORS
# ============================================================

def train_generator():

    while True:

        shuffled = train_df.sample(
            frac=1,
            random_state=None
        )

        for row in shuffled.itertuples(
            index=False
        ):

            image_id = str(
                getattr(
                    row,
                    image_column
                )
            )

            label = float(
                getattr(
                    row,
                    "binary_label"
                )
            )

            image = load_image(
                image_id
            )

            yield image, label


def validation_generator():

    for row in val_df.itertuples(
        index=False
    ):

        image_id = str(
            getattr(
                row,
                image_column
            )
        )

        label = float(
            getattr(
                row,
                "binary_label"
            )
        )

        image = load_image(
            image_id
        )

        yield image, label


# ============================================================
# TF.DATA DATASETS
# ============================================================

print()
print("CREATING TF.DATA DATASETS")
print("-" * 70)

train_dataset = tf.data.Dataset.from_generator(
    train_generator,
    output_signature=(
        tf.TensorSpec(
            shape=(224, 224, 3),
            dtype=tf.float32
        ),
        tf.TensorSpec(
            shape=(),
            dtype=tf.float32
        )
    )
)

train_dataset = (
    train_dataset
    .batch(BATCH_SIZE)
    .prefetch(tf.data.AUTOTUNE)
)

val_dataset = tf.data.Dataset.from_generator(
    validation_generator,
    output_signature=(
        tf.TensorSpec(
            shape=(224, 224, 3),
            dtype=tf.float32
        ),
        tf.TensorSpec(
            shape=(),
            dtype=tf.float32
        )
    )
)

val_dataset = (
    val_dataset
    .batch(BATCH_SIZE)
    .prefetch(tf.data.AUTOTUNE)
)


# ============================================================
# STEPS
# ============================================================

steps_per_epoch = int(
    np.ceil(
        len(train_df)
        / BATCH_SIZE
    )
)

validation_steps = int(
    np.ceil(
        len(val_df)
        / BATCH_SIZE
    )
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
    int(classes[i]): float(
        class_weights_array[i]
    )
    for i in range(
        len(classes)
    )
}

print(
    f"Class weight 0 : "
    f"{class_weights[0]:.4f}"
)

print(
    f"Class weight 1 : "
    f"{class_weights[1]:.4f}"
)


# ============================================================
# CUSTOM METRICS
# ============================================================

precision_metric = tf.keras.metrics.Precision(
    name="precision"
)

auc_metric = tf.keras.metrics.AUC(
    name="roc_auc"
)

recall_metric = tf.keras.metrics.Recall(
    name="sensitivity"
)


# ============================================================
# BUILD RESNET101
# ============================================================

print()
print("BUILDING RESNET101")
print("-" * 70)

base_model = ResNet101(
    include_top=False,
    weights="imagenet",
    input_shape=(
        224,
        224,
        3
    )
)

# Freeze pretrained backbone
base_model.trainable = False


inputs = layers.Input(
    shape=(
        224,
        224,
        3
    )
)

x = base_model(
    inputs,
    training=False
)

x = layers.GlobalAveragePooling2D()(x)

x = layers.Dropout(
    0.4
)(x)

outputs = layers.Dense(
    1,
    activation="sigmoid"
)(x)

model = models.Model(
    inputs,
    outputs,
    name="ResNet101_HAM10000"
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
        precision_metric,
        auc_metric,
        recall_metric
    ]
)


model.summary()


# ============================================================
# CALLBACKS
# ============================================================

best_checkpoint = (
    CHECKPOINT_DIR
    / "ResNet101_best.keras"
)

latest_checkpoint = (
    CHECKPOINT_DIR
    / "ResNet101_latest.keras"
)

final_model = (
    OUTPUT_DIR
    / "ResNet101_final.keras"
)

training_log = (
    OUTPUT_DIR
    / "ResNet101_training_log.csv"
)

training_history = (
    OUTPUT_DIR
    / "ResNet101_training_history.json"
)


checkpoint_best = tf.keras.callbacks.ModelCheckpoint(
    filepath=str(best_checkpoint),
    monitor="val_roc_auc",
    mode="max",
    save_best_only=True,
    save_weights_only=False,
    verbose=1
)

checkpoint_latest = tf.keras.callbacks.ModelCheckpoint(
    filepath=str(latest_checkpoint),
    monitor="val_roc_auc",
    mode="max",
    save_best_only=False,
    save_weights_only=False,
    verbose=1
)

csv_logger = tf.keras.callbacks.CSVLogger(
    str(training_log),
    append=False
)

early_stopping = tf.keras.callbacks.EarlyStopping(
    monitor="val_roc_auc",
    mode="max",
    patience=3,
    restore_best_weights=True,
    verbose=1
)


# ============================================================
# TRAINING
# ============================================================

print()
print("=" * 70)
print("STARTING RESNET101 TRAINING")
print("=" * 70)

history = model.fit(
    train_dataset,
    epochs=EPOCHS,
    steps_per_epoch=steps_per_epoch,
    validation_data=val_dataset,
    validation_steps=validation_steps,
    class_weight=class_weights,
    callbacks=[
        checkpoint_best,
        checkpoint_latest,
        csv_logger,
        early_stopping
    ],
    verbose=1
)


# ============================================================
# SAVE FINAL MODEL
# ============================================================

model.save(
    final_model
)


# ============================================================
# SAVE TRAINING HISTORY
# ============================================================

history_data = {
    key: [
        float(value)
        for value in values
    ]
    for key, values in history.history.items()
}

with open(
    training_history,
    "w"
) as f:

    json.dump(
        history_data,
        f,
        indent=4
    )


# ============================================================
# FINAL MESSAGE
# ============================================================

print()
print("=" * 70)
print("RESNET101 TRAINING COMPLETE")
print("=" * 70)

print()
print(
    f"Best checkpoint  : {best_checkpoint}"
)

print(
    f"Latest checkpoint: {latest_checkpoint}"
)

print(
    f"Final model      : {final_model}"
)

print(
    f"Training log     : {training_log}"
)

print(
    f"Training history : {training_history}"
)

print()
print("Class weighting was used.")
print(f"Epoch limit was {EPOCHS}.")
print()
print("Done.")