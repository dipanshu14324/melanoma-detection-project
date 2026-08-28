from pathlib import Path
import json
import numpy as np
import pandas as pd
import tensorflow as tf

from tensorflow.keras import layers, models
from tensorflow.keras.applications import ConvNeXtTiny

from sklearn.utils.class_weight import compute_class_weight


# ============================================================
# HAM10000 - CONVNEXT TINY TRAINING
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

IMG_SIZE = (224, 224)

BATCH_SIZE = 16

EPOCHS = 5

SEED = 42


# ============================================================
# OUTPUT FILES
# ============================================================

BEST_MODEL = (
    CHECKPOINT_DIR
    / "ConvNeXtTiny_best.keras"
)

LATEST_MODEL = (
    CHECKPOINT_DIR
    / "ConvNeXtTiny_latest.keras"
)

FINAL_MODEL = (
    OUTPUT_DIR
    / "ConvNeXtTiny_final.keras"
)

TRAINING_LOG = (
    OUTPUT_DIR
    / "ConvNeXtTiny_training_log.csv"
)

HISTORY_FILE = (
    OUTPUT_DIR
    / "ConvNeXtTiny_training_history.json"
)


print("=" * 70)
print("HAM10000 - CONVNEXT TINY TRAINING")
print("=" * 70)


# ============================================================
# LOAD DATASET SPLIT
# ============================================================

print()
print("LOADING DATASET SPLIT")
print("-" * 70)

df = pd.read_csv(
    SPLIT_FILE
)

print(
    f"Total      : {len(df)}"
)

print(
    f"Train      : {len(df[df['split'] == 'train'])}"
)

print(
    f"Validation : {len(df[df['split'] == 'validation'])}"
)

print(
    f"Test       : {len(df[df['split'] == 'test'])}"
)


# ============================================================
# CHECK REQUIRED COLUMNS
# ============================================================

required_columns = [
    "image_id",
    "binary_label",
    "split"
]

missing_columns = [
    col
    for col in required_columns
    if col not in df.columns
]

if missing_columns:

    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )


# ============================================================
# CREATE TRAIN / VALIDATION DATAFRAMES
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
# CREATE DATA GENERATOR
# ============================================================

print()
print("CREATING TF.DATA DATASETS")
print("-" * 70)


def data_generator(dataframe):

    for row in dataframe.itertuples(
        index=False
    ):

        image_id = str(
            row.image_id
        )

        image_path = (
            MODEL_READY_DIR
            / f"{image_id}.npy"
        )

        if not image_path.exists():

            print(
                f"Missing image: {image_id}"
            )

            continue

        try:

            image = np.load(
                image_path,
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
                    f"Unexpected shape: "
                    f"{image.shape}"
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
# CALCULATE CLASS WEIGHTS
# ============================================================

print()
print("CALCULATING CLASS WEIGHTS")
print("-" * 70)

classes = np.array(
    [0, 1]
)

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
    f"Class weight 0 : "
    f"{class_weights[0]:.4f}"
)

print(
    f"Class weight 1 : "
    f"{class_weights[1]:.4f}"
)


# ============================================================
# BUILD CONVNEXT TINY
# ============================================================

print()
print("BUILDING CONVNEXT TINY")
print("-" * 70)


base_model = ConvNeXtTiny(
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
    0.30
)(x)

outputs = layers.Dense(
    1,
    activation="sigmoid"
)(x)


model = models.Model(
    inputs,
    outputs,
    name="ConvNeXtTiny_HAM10000"
)


model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=1e-3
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
    patience=3,
    restore_best_weights=True,
    verbose=1
)


# ============================================================
# TRAINING
# ============================================================

print()
print("=" * 70)
print("STARTING CONVNEXT TINY TRAINING")
print("=" * 70)

print()
print(
    f"Epoch limit: {EPOCHS}"
)

print(
    "Class weighting: ENABLED"
)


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
# SAVE TRAINING HISTORY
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
# TRAINING COMPLETE
# ============================================================

print()
print("=" * 70)
print("CONVNEXT TINY TRAINING COMPLETE")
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

print()
print("Done.")