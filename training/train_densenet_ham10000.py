from pathlib import Path
import json
import numpy as np
import pandas as pd
import tensorflow as tf

from tensorflow.keras import layers, models
from tensorflow.keras.applications import DenseNet121
from sklearn.utils.class_weight import compute_class_weight


# ============================================================
# HAM10000 - DENSENET121 TRAINING
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

BASE_DIR = ROOT / "data" / "processed" / "HAM10000"

METADATA_DIR = BASE_DIR / "metadata"
MODEL_READY_DIR = BASE_DIR / "model_ready"

RESULTS_DIR = ROOT / "results" / "HAM10000"
CHECKPOINT_DIR = RESULTS_DIR / "checkpoints"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

SPLIT_FILE = METADATA_DIR / "dataset_split_ham10000.csv"

BEST_MODEL = CHECKPOINT_DIR / "DenseNet121_best.keras"
LATEST_MODEL = CHECKPOINT_DIR / "DenseNet121_latest.keras"
FINAL_MODEL = RESULTS_DIR / "DenseNet121_final.keras"

TRAIN_LOG = RESULTS_DIR / "DenseNet121_training_log.csv"

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16

# You requested 5 epochs
EPOCHS = 5

SEED = 42

np.random.seed(SEED)
tf.random.set_seed(SEED)


print("=" * 70)
print("HAM10000 - DENSENET121 TRAINING")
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

print()
print("COLUMNS")
print("-" * 70)
print(list(df.columns))


# ============================================================
# SPLIT DATA
# ============================================================

train_df = df[df["split"] == "train"].copy()
val_df = df[df["split"] == "validation"].copy()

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

def create_dataset(dataframe, shuffle=False):

    def generator():

        for row in dataframe.itertuples(index=False):

            # IMPORTANT:
            # HAM10000 uses image_id, NOT image

            image_id = str(row.image_id)

            label = np.float32(row.binary_label)

            image_path = MODEL_READY_DIR / f"{image_id}.npy"

            if not image_path.exists():
                print(f"Missing image: {image_path}")
                continue

            image = np.load(
                image_path,
                allow_pickle=False
            ).astype(np.float32)

            # Model-ready data is HWC: (224,224,3)

            if image.shape != (224, 224, 3):
                raise ValueError(
                    f"Unexpected shape for {image_id}: {image.shape}"
                )

            yield image, label

    dataset = tf.data.Dataset.from_generator(
        generator,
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

    if shuffle:
        dataset = dataset.shuffle(
            buffer_size=len(dataframe),
            seed=SEED,
            reshuffle_each_iteration=True
        )

    dataset = dataset.batch(
        BATCH_SIZE
    )

    dataset = dataset.prefetch(
        tf.data.AUTOTUNE
    )

    return dataset


# ============================================================
# CREATE DATASETS
# ============================================================

print()
print("CREATING TF.DATA DATASETS")
print("-" * 70)

train_dataset = create_dataset(
    train_df,
    shuffle=True
)

val_dataset = create_dataset(
    val_df,
    shuffle=False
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
    0: float(class_weights_array[0]),
    1: float(class_weights_array[1])
}

print(
    f"Class weight 0 : {class_weights[0]:.4f}"
)

print(
    f"Class weight 1 : {class_weights[1]:.4f}"
)


# ============================================================
# BUILD DENSENET121
# ============================================================

print()
print("=" * 70)
print("BUILDING DENSENET121")
print("=" * 70)

base_model = DenseNet121(
    include_top=False,
    weights="imagenet",
    input_shape=(224, 224, 3)
)

# Freeze pretrained backbone
base_model.trainable = False


inputs = layers.Input(
    shape=(224, 224, 3)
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
    name="DenseNet121_HAM10000"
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

        "accuracy",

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

checkpoint_best = tf.keras.callbacks.ModelCheckpoint(

    filepath=str(BEST_MODEL),

    monitor="val_roc_auc",

    mode="max",

    save_best_only=True,

    verbose=1
)


checkpoint_latest = tf.keras.callbacks.ModelCheckpoint(

    filepath=str(LATEST_MODEL),

    save_best_only=False,

    verbose=0
)


early_stopping = tf.keras.callbacks.EarlyStopping(

    monitor="val_roc_auc",

    mode="max",

    patience=2,

    restore_best_weights=True,

    verbose=1
)


csv_logger = tf.keras.callbacks.CSVLogger(

    str(TRAIN_LOG),

    append=False
)


# ============================================================
# TRAIN
# ============================================================

print()
print("=" * 70)
print("STARTING DENSENET121 TRAINING")
print("=" * 70)

print(
    f"Epochs     : {EPOCHS}"
)

print(
    f"Batch size : {BATCH_SIZE}"
)


history = model.fit(

    train_dataset,

    validation_data=val_dataset,

    epochs=EPOCHS,

    class_weight=class_weights,

    callbacks=[

        checkpoint_best,

        checkpoint_latest,

        early_stopping,

        csv_logger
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

history_path = RESULTS_DIR / "DenseNet121_training_history.json"

history_clean = {
    key: [float(x) for x in values]
    for key, values in history.history.items()
}

with open(
    history_path,
    "w"
) as f:

    json.dump(
        history_clean,
        f,
        indent=4
    )


# ============================================================
# FINAL OUTPUT
# ============================================================

print()
print("=" * 70)
print("DENSENET121 TRAINING COMPLETE")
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
    f"Training log     : {TRAIN_LOG}"
)

print(
    f"Training history : {history_path}"
)

print()
print("Class weighting was used.")
print(f"Epoch limit was {EPOCHS}.")
print()
print("Done.")