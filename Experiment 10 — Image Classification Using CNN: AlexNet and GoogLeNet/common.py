"""
Common utilities for AlexNet and GoogLeNet.
"""

from pathlib import Path

import json
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf

from tensorflow.keras import layers

from tensorflow.keras.datasets import cifar10

from tensorflow.keras.callbacks import EarlyStopping

from sklearn.model_selection import train_test_split

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support
)


# Configuration

SEED = 42
EPOCHS = 20
BATCH_SIZE = 64
LEARNING_RATE = 0.001

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"

OUTPUT_DIR.mkdir(exist_ok=True)

CLASS_NAMES = [
    "Airplane",
    "Automobile",
    "Bird",
    "Cat",
    "Deer",
    "Dog",
    "Frog",
    "Horse",
    "Ship",
    "Truck"
]

NUM_CLASSES = len(CLASS_NAMES)


# Set random seeds

def set_seed():

    tf.keras.utils.set_random_seed(SEED)


# Load and preprocess CIFAR-10

def load_data():

    (X_train, y_train), (X_test, y_test) = (
        cifar10.load_data()
    )

    X_train = X_train.astype("float32") / 255.0
    X_test = X_test.astype("float32") / 255.0

    y_train = y_train.ravel()
    y_test = y_test.ravel()

    X_train, X_val, y_train, y_val = (
        train_test_split(
            X_train,
            y_train,
            test_size=5000,
            random_state=SEED,
            stratify=y_train
        )
    )

    print("\nDataset Information")

    print("Training Images:", X_train.shape)
    print("Validation Images:", X_val.shape)
    print("Testing Images:", X_test.shape)
    print("Number of Classes:", NUM_CLASSES)

    return (
        X_train,
        y_train,
        X_val,
        y_val,
        X_test,
        y_test
    )


# Data augmentation

def create_augmentation():

    return tf.keras.Sequential([

        layers.RandomFlip(
            "horizontal",
            seed=SEED
        ),

        layers.RandomRotation(
            0.05,
            seed=SEED + 1
        ),

        layers.RandomTranslation(
            0.1,
            0.1,
            seed=SEED + 2
        )

    ], name="data_augmentation")


# Display dataset samples

def plot_dataset_samples(X, y):

    figure, axes = plt.subplots(
        4,
        5,
        figsize=(12, 10)
    )

    for index, axis in enumerate(axes.ravel()):

        axis.imshow(X[index])

        axis.set_title(
            CLASS_NAMES[int(y[index])]
        )

        axis.axis("off")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "cifar10_samples.png",
        dpi=150
    )

    plt.close(figure)


# Compile model

def compile_model(model):

    model.compile(

        optimizer=tf.keras.optimizers.Adam(
            learning_rate=LEARNING_RATE
        ),

        loss="sparse_categorical_crossentropy",

        metrics=["accuracy"]

    )

    return model


# Train model

def train_model(
    model,
    X_train,
    y_train,
    X_val,
    y_val,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE
):

    early_stopping = EarlyStopping(

        monitor="val_loss",

        patience=5,

        restore_best_weights=True

    )

    start_time = time.perf_counter()

    history = model.fit(

        X_train,
        y_train,

        validation_data=(X_val, y_val),

        epochs=epochs,

        batch_size=batch_size,

        callbacks=[early_stopping],

        verbose=1

    )

    training_time = (
        time.perf_counter() - start_time
    )

    return history, training_time


# Plot learning curves

def plot_training_history(
    history,
    model_name,
    output_dir
):

    history_df = pd.DataFrame(
        history.history
    )

    history_df.insert(
        0,
        "Epoch",
        np.arange(1, len(history_df) + 1)
    )

    history_df.to_csv(
        output_dir / "training_history.csv",
        index=False
    )

    figure, axes = plt.subplots(
        1,
        2,
        figsize=(13, 5)
    )

    axes[0].plot(
        history_df["Epoch"],
        history_df["accuracy"],
        label="Training Accuracy"
    )

    axes[0].plot(
        history_df["Epoch"],
        history_df["val_accuracy"],
        label="Validation Accuracy"
    )

    axes[0].set_title(
        f"{model_name} Accuracy"
    )

    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(
        history_df["Epoch"],
        history_df["loss"],
        label="Training Loss"
    )

    axes[1].plot(
        history_df["Epoch"],
        history_df["val_loss"],
        label="Validation Loss"
    )

    axes[1].set_title(
        f"{model_name} Loss"
    )

    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        output_dir / "learning_curves.png",
        dpi=150
    )

    plt.close(figure)


# Evaluate model

def evaluate_model(
    model,
    X_test,
    y_test,
    model_name,
    output_dir
):

    test_loss, _ = model.evaluate(
        X_test,
        y_test,
        verbose=0
    )

    probabilities = model.predict(
        X_test,
        verbose=0
    )

    predictions = np.argmax(
        probabilities,
        axis=1
    )

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    precision, recall, f1, _ = (
        precision_recall_fscore_support(
            y_test,
            predictions,
            labels=np.arange(NUM_CLASSES),
            average="macro",
            zero_division=0
        )
    )

    report = classification_report(

        y_test,
        predictions,

        labels=np.arange(NUM_CLASSES),

        target_names=CLASS_NAMES,

        zero_division=0

    )

    print(f"\n{model_name} Classification Report")
    print(report)

    with open(
        output_dir / "classification_report.txt",
        "w",
        encoding="utf-8"
    ) as file:

        file.write(report)

    # Confusion matrix

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=np.arange(NUM_CLASSES)
    )

    pd.DataFrame(

        matrix,

        index=CLASS_NAMES,

        columns=CLASS_NAMES

    ).to_csv(
        output_dir / "confusion_matrix.csv"
    )

    plt.figure(figsize=(11, 9))

    sns.heatmap(

        matrix,

        annot=True,

        fmt="d",

        cmap="Blues",

        xticklabels=CLASS_NAMES,

        yticklabels=CLASS_NAMES

    )

    plt.xlabel("Predicted Class")
    plt.ylabel("Actual Class")

    plt.title(
        f"{model_name} Confusion Matrix"
    )

    plt.tight_layout()

    plt.savefig(
        output_dir / "confusion_matrix.png",
        dpi=150
    )

    plt.close()

    # Save prediction records

    prediction_df = pd.DataFrame({

        "Image_ID": np.arange(len(y_test)),

        "Actual_Class": [
            CLASS_NAMES[int(label)]
            for label in y_test
        ],

        "Predicted_Class": [
            CLASS_NAMES[int(label)]
            for label in predictions
        ],

        "Confidence": np.max(
            probabilities,
            axis=1
        ),

        "Correct": predictions == y_test

    })

    prediction_df.to_csv(
        output_dir / "test_predictions.csv",
        index=False
    )

    metrics = {

        "Test_Accuracy": float(accuracy),

        "Test_Loss": float(test_loss),

        "Macro_Precision": float(precision),

        "Macro_Recall": float(recall),

        "Macro_F1": float(f1)

    }

    return metrics, predictions, probabilities


# Visualize sample predictions

def plot_predictions(
    X_test,
    y_test,
    predictions,
    probabilities,
    model_name,
    output_dir
):

    figure, axes = plt.subplots(
        4,
        5,
        figsize=(15, 12)
    )

    for index, axis in enumerate(axes.ravel()):

        actual = int(y_test[index])

        predicted = int(predictions[index])

        confidence = float(
            probabilities[index, predicted]
        )

        color = (
            "green"
            if actual == predicted
            else "red"
        )

        axis.imshow(X_test[index])

        axis.set_title(

            f"Actual: {CLASS_NAMES[actual]}\n"
            f"Pred: {CLASS_NAMES[predicted]}\n"
            f"Score: {confidence:.2f}",

            fontsize=9,

            color=color

        )

        axis.axis("off")

    figure.suptitle(
        f"{model_name} Sample Predictions"
    )

    plt.tight_layout()

    plt.savefig(
        output_dir / "sample_predictions.png",
        dpi=150
    )

    plt.close(figure)


# Execute complete experiment

def run_experiment(
    build_model,
    model_name,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE
):

    tf.keras.backend.clear_session()

    set_seed()

    model_output_dir = (
        OUTPUT_DIR / model_name.lower()
    )

    model_output_dir.mkdir(exist_ok=True)

    print("=" * 60)
    print(model_name.upper())
    print("=" * 60)

    print("TensorFlow Version:", tf.__version__)

    devices = tf.config.list_physical_devices("GPU")

    print("Available GPUs:", len(devices))

    (
        X_train,
        y_train,
        X_val,
        y_val,
        X_test,
        y_test
    ) = load_data()

    plot_dataset_samples(X_train, y_train)

    model = build_model()

    model = compile_model(model)

    model.summary()

    with open(
        model_output_dir / "model_summary.txt",
        "w",
        encoding="utf-8"
    ) as file:

        model.summary(
            print_fn=lambda line: file.write(
                line + "\n"
            )
        )

    history, training_time = train_model(

        model,
        X_train,
        y_train,
        X_val,
        y_val,
        epochs,
        batch_size

    )

    plot_training_history(
        history,
        model_name,
        model_output_dir
    )

    metrics, predictions, probabilities = (
        evaluate_model(
            model,
            X_test,
            y_test,
            model_name,
            model_output_dir
        )
    )

    plot_predictions(
        X_test,
        y_test,
        predictions,
        probabilities,
        model_name,
        model_output_dir
    )

    model.save(
        model_output_dir /
        f"{model_name.lower()}.keras"
    )

    results = {

        "Model": model_name,

        "Parameters": int(model.count_params()),

        "Training_Images": len(X_train),

        "Validation_Images": len(X_val),

        "Testing_Images": len(X_test),

        "Maximum_Epochs": epochs,

        "Batch_Size": batch_size,

        "Learning_Rate": LEARNING_RATE,

        "Random_Seed": SEED,

        "TensorFlow_Version": tf.__version__,

        "GPU_Count": len(devices),

        "Epochs_Completed": len(
            history.history["loss"]
        ),

        "Best_Validation_Epoch": int(
            np.argmin(history.history["val_loss"])
        ) + 1,

        "Training_Time_Seconds": float(
            training_time
        ),

        **metrics

    }

    with open(

        model_output_dir / "results.json",

        "w",

        encoding="utf-8"

    ) as file:

        json.dump(results, file, indent=4)

    print("\nFinal Results")

    for key, value in results.items():

        print(f"{key}: {value}")

    print("\nResults saved in:", model_output_dir)

    return results
