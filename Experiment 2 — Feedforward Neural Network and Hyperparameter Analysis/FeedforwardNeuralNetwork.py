"""
Experiment 2: Feedforward Neural Network
and Hyperparameter Analysis

Dataset: Fashion-MNIST
Framework: TensorFlow and Keras
"""

from pathlib import Path
import time
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf

from tensorflow import keras
from tensorflow.keras import layers

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    confusion_matrix
)


# 1. Configuration

SEED = 42

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

keras.utils.set_random_seed(SEED)

CLASS_NAMES = [

    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot"

]

print("=" * 65)
print("FEEDFORWARD NEURAL NETWORK")
print("HYPERPARAMETER ANALYSIS")
print("=" * 65)

print("TensorFlow Version:", tf.__version__)

print(
    "Available GPUs:",
    tf.config.list_physical_devices("GPU")
)


# 2. Load Fashion-MNIST dataset

(x_all, y_all), (x_test, y_test) = (
    keras.datasets.fashion_mnist.load_data()
)

print("\nOriginal Dataset Shapes:")

print("Training:", x_all.shape)
print("Testing:", x_test.shape)


# 3. Data preprocessing

x_all = x_all.astype("float32") / 255.0

x_test = x_test.astype("float32") / 255.0

x_train, x_val, y_train, y_val = (
    train_test_split(

        x_all,
        y_all,

        test_size=10000,

        random_state=SEED,

        stratify=y_all

    )
)

del x_all, y_all

print("\nPreprocessed Dataset Shapes:")

print("Training:", x_train.shape)
print("Validation:", x_val.shape)
print("Testing:", x_test.shape)


# 4. Visualize dataset

fig, axes = plt.subplots(
    2, 5, figsize=(13, 6)
)

for i, ax in enumerate(axes.flat):

    ax.imshow(
        x_train[i],
        cmap="gray"
    )

    ax.set_title(
        CLASS_NAMES[y_train[i]]
    )

    ax.axis("off")

fig.suptitle("Fashion-MNIST Sample Images")

fig.tight_layout()

fig.savefig(

    OUTPUT_DIR / "fashion_mnist_samples.png",

    dpi=150

)

plt.show()
plt.close(fig)


# 5. Baseline configuration

BASELINE = {

    "hidden_units": (128, 64),

    "activation": "relu",

    "optimizer": "adam",

    "learning_rate": 0.001,

    "batch_size": 128,

    "epochs": 5,

    "dropout": 0.0

}


# 6. Define hyperparameter configurations

CONFIGURATIONS = {

    "Baseline": {
        **BASELINE
    },

    "Low Learning Rate": {
        **BASELINE,
        "learning_rate": 0.0001
    },

    "High Learning Rate": {
        **BASELINE,
        "learning_rate": 0.01
    },

    "Small Batch": {
        **BASELINE,
        "batch_size": 32
    },

    "Large Batch": {
        **BASELINE,
        "batch_size": 256
    },

    "Tanh Activation": {
        **BASELINE,
        "activation": "tanh"
    },

    "Sigmoid Activation": {
        **BASELINE,
        "activation": "sigmoid"
    },

    "SGD Optimizer": {
        **BASELINE,
        "optimizer": "sgd"
    },

    "RMSprop Optimizer": {
        **BASELINE,
        "optimizer": "rmsprop"
    },

    "Wider Network": {
        **BASELINE,
        "hidden_units": (256, 128)
    },

    "Dropout": {
        **BASELINE,
        "dropout": 0.3
    },

    "More Epochs": {
        **BASELINE,
        "epochs": 10
    }

}


# 7. Define optimizer

def get_optimizer(name, learning_rate):

    if name == "adam":

        return keras.optimizers.Adam(
            learning_rate=learning_rate
        )

    elif name == "sgd":

        return keras.optimizers.SGD(
            learning_rate=learning_rate
        )

    elif name == "rmsprop":

        return keras.optimizers.RMSprop(
            learning_rate=learning_rate
        )

    raise ValueError(
        f"Unsupported optimizer: {name}"
    )


# 8. Build feedforward neural network

def build_model(config):

    model = keras.Sequential()

    model.add(
        keras.Input(shape=(28, 28))
    )

    model.add(
        layers.Flatten()
    )

    for units in config["hidden_units"]:

        model.add(

            layers.Dense(

                units,

                activation=config["activation"]

            )

        )

        if config["dropout"] > 0:

            model.add(

                layers.Dropout(
                    config["dropout"]
                )

            )

    model.add(

        layers.Dense(
            10,
            activation="softmax"
        )

    )

    model.compile(

        optimizer=get_optimizer(

            config["optimizer"],

            config["learning_rate"]

        ),

        loss="sparse_categorical_crossentropy",

        metrics=["accuracy"]

    )

    return model


# 9. Display baseline model

baseline_model = build_model(BASELINE)

print("\nBaseline Model Architecture:")

baseline_model.summary()

print(

    "Total Parameters:",

    baseline_model.count_params()

)

del baseline_model


# 10. Initialize result storage

results = []

histories = {}

best_name = None

best_val_accuracy = -1.0

best_model_path = (
    OUTPUT_DIR / "best_model.keras"
)


# 11. Train all configurations

for name, config in CONFIGURATIONS.items():

    keras.backend.clear_session()

    keras.utils.set_random_seed(SEED)

    print("\n" + "=" * 65)

    print("EXPERIMENT:", name)

    print("=" * 65)

    print("Configuration:", config)

    model = build_model(config)

    start_time = time.perf_counter()

    history = model.fit(

        x_train,
        y_train,

        validation_data=(x_val, y_val),

        epochs=config["epochs"],

        batch_size=config["batch_size"],

        shuffle=True,

        verbose=2

    )

    training_time = (
        time.perf_counter() - start_time
    )

    train_accuracy = float(
        history.history["accuracy"][-1]
    )

    val_accuracy = float(
        history.history["val_accuracy"][-1]
    )

    train_loss = float(
        history.history["loss"][-1]
    )

    val_loss = float(
        history.history["val_loss"][-1]
    )

    histories[name] = history.history

    results.append({

        "Experiment": name,

        "Hidden_Units": str(
            config["hidden_units"]
        ),

        "Activation": config["activation"],

        "Optimizer": config["optimizer"],

        "Learning_Rate": config["learning_rate"],

        "Batch_Size": config["batch_size"],

        "Epochs": config["epochs"],

        "Dropout": config["dropout"],

        "Parameters": model.count_params(),

        "Training_Accuracy": train_accuracy,

        "Validation_Accuracy": val_accuracy,

        "Training_Loss": train_loss,

        "Validation_Loss": val_loss,

        "Training_Time_Seconds": training_time

    })

    print(

        f"Training Accuracy: "
        f"{train_accuracy * 100:.2f}%"

    )

    print(

        f"Validation Accuracy: "
        f"{val_accuracy * 100:.2f}%"

    )

    print(

        f"Validation Loss: "
        f"{val_loss:.6f}"

    )

    print(

        f"Training Time: "
        f"{training_time:.2f} seconds"

    )

    # Select best model using validation accuracy

    if val_accuracy > best_val_accuracy:

        best_val_accuracy = val_accuracy

        best_name = name

        model.save(best_model_path)

        print("New best model saved.")

    del model


# 12. Compare experimental results

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(

    by="Validation_Accuracy",

    ascending=False,

    kind="stable"

).reset_index(drop=True)

print("\n" + "=" * 65)

print("HYPERPARAMETER COMPARISON")

print("=" * 65)

print(

    results_df[

        [

            "Experiment",

            "Training_Accuracy",

            "Validation_Accuracy",

            "Validation_Loss",

            "Training_Time_Seconds"

        ]

    ].to_string(

        index=False,

        float_format=lambda x: f"{x:.6f}"

    )

)

results_df.to_csv(

    OUTPUT_DIR / "hyperparameter_results.csv",

    index=False

)


# 13. Save training histories

with open(

    OUTPUT_DIR / "training_histories.json",

    "w",

    encoding="utf-8"

) as file:

    json.dump(

        histories,

        file,

        indent=4,

        default=float

    )


# 14. Load best-performing model

best_model = keras.models.load_model(
    best_model_path
)

print("\n" + "=" * 65)

print("BEST MODEL CONFIGURATION")

print("=" * 65)

print("Best Experiment:", best_name)

print(

    "Configuration:",

    CONFIGURATIONS[best_name]

)

print(

    f"Validation Accuracy: "
    f"{best_val_accuracy * 100:.2f}%"

)


# 15. Evaluate on independent test dataset

test_loss, test_accuracy = best_model.evaluate(

    x_test,

    y_test,

    verbose=0

)

print(

    f"\nTest Accuracy: "
    f"{test_accuracy * 100:.2f}%"

)

print(

    f"Test Loss: "
    f"{test_loss:.6f}"

)

best_results = {

    "Best_Experiment": best_name,

    "Configuration": CONFIGURATIONS[best_name],

    "Validation_Accuracy": best_val_accuracy,

    "Test_Accuracy": float(test_accuracy),

    "Test_Loss": float(test_loss)

}

with open(

    OUTPUT_DIR / "best_model_results.json",

    "w",

    encoding="utf-8"

) as file:

    json.dump(

        best_results,

        file,

        indent=4

    )


# 16. Generate predictions

probabilities = best_model.predict(

    x_test,

    verbose=0

)

y_pred = np.argmax(

    probabilities,

    axis=1

)


# 17. Classification report

report = classification_report(

    y_test,

    y_pred,

    labels=list(range(10)),

    target_names=CLASS_NAMES,

    zero_division=0

)

print("\nClassification Report:")

print(report)

with open(

    OUTPUT_DIR / "classification_report.txt",

    "w",

    encoding="utf-8"

) as file:

    file.write(report)


# 18. Confusion matrix

cm = confusion_matrix(

    y_test,

    y_pred,

    labels=list(range(10))

)

plt.figure(figsize=(11, 9))

sns.heatmap(

    cm,

    annot=True,

    fmt="d",

    cmap="Blues",

    xticklabels=CLASS_NAMES,

    yticklabels=CLASS_NAMES

)

plt.xlabel("Predicted Class")

plt.ylabel("Actual Class")

plt.title("Best Model - Confusion Matrix")

plt.tight_layout()

plt.savefig(

    OUTPUT_DIR / "confusion_matrix.png",

    dpi=150

)

plt.show()
plt.close()


# 19. Validation accuracy comparison

plt.figure(figsize=(11, 7))

bars = plt.barh(

    results_df["Experiment"],

    results_df["Validation_Accuracy"] * 100

)

plt.bar_label(

    bars,

    fmt="%.2f%%",

    padding=3

)

plt.gca().invert_yaxis()

plt.xlim(0, 110)

plt.xlabel("Validation Accuracy (%)")

plt.title("Hyperparameter Accuracy Comparison")

plt.tight_layout()

plt.savefig(

    OUTPUT_DIR / "accuracy_comparison.png",

    dpi=150

)

plt.show()
plt.close()


# 20. Validation loss comparison

plt.figure(figsize=(11, 7))

plt.barh(

    results_df["Experiment"],

    results_df["Validation_Loss"]

)

plt.gca().invert_yaxis()

plt.xlabel("Validation Loss")

plt.title("Hyperparameter Loss Comparison")

plt.tight_layout()

plt.savefig(

    OUTPUT_DIR / "loss_comparison.png",

    dpi=150

)

plt.show()
plt.close()


# 21. Training time comparison

plt.figure(figsize=(11, 7))

plt.barh(

    results_df["Experiment"],

    results_df["Training_Time_Seconds"]

)

plt.gca().invert_yaxis()

plt.xlabel("Training Time (Seconds)")

plt.title("Hyperparameter Training Time Comparison")

plt.tight_layout()

plt.savefig(

    OUTPUT_DIR / "training_time_comparison.png",

    dpi=150

)

plt.show()
plt.close()


# 22. Best model learning curves

best_history = histories[best_name]

epochs = range(

    1,

    len(best_history["accuracy"]) + 1

)

fig, axes = plt.subplots(

    1, 2, figsize=(13, 5)

)

axes[0].plot(

    epochs,

    best_history["accuracy"],

    marker="o",

    label="Training Accuracy"

)

axes[0].plot(

    epochs,

    best_history["val_accuracy"],

    marker="o",

    label="Validation Accuracy"

)

axes[0].set_xlabel("Epoch")

axes[0].set_ylabel("Accuracy")

axes[0].set_title("Accuracy Learning Curve")

axes[0].legend()

axes[0].grid(alpha=0.3)

axes[1].plot(

    epochs,

    best_history["loss"],

    marker="o",

    label="Training Loss"

)

axes[1].plot(

    epochs,

    best_history["val_loss"],

    marker="o",

    label="Validation Loss"

)

axes[1].set_xlabel("Epoch")

axes[1].set_ylabel("Loss")

axes[1].set_title("Loss Learning Curve")

axes[1].legend()

axes[1].grid(alpha=0.3)

fig.tight_layout()

fig.savefig(

    OUTPUT_DIR / "best_model_learning_curves.png",

    dpi=150

)

plt.show()
plt.close(fig)


# 23. Visualize predictions

fig, axes = plt.subplots(

    3, 4, figsize=(13, 10)

)

for i, ax in enumerate(axes.flat):

    actual = CLASS_NAMES[y_test[i]]

    predicted = CLASS_NAMES[y_pred[i]]

    confidence = np.max(probabilities[i])

    color = (

        "green"

        if y_test[i] == y_pred[i]

        else "red"

    )

    ax.imshow(

        x_test[i],

        cmap="gray"

    )

    ax.set_title(

        f"Actual: {actual}\n"

        f"Predicted: {predicted}\n"

        f"Confidence: {confidence:.2%}",

        color=color,

        fontsize=9

    )

    ax.axis("off")

fig.suptitle("Fashion-MNIST Predictions")

fig.tight_layout()

fig.savefig(

    OUTPUT_DIR / "sample_predictions.png",

    dpi=150

)

plt.show()
plt.close(fig)


# 24. Final result

print("\n" + "=" * 65)

print("EXPERIMENT COMPLETED")

print("=" * 65)

print(

    "Configurations Tested:",

    len(CONFIGURATIONS)

)

print("Best Configuration:", best_name)

print(

    f"Best Validation Accuracy: "
    f"{best_val_accuracy * 100:.2f}%"

)

print(

    f"Final Test Accuracy: "
    f"{test_accuracy * 100:.2f}%"

)

print("Results saved in:", OUTPUT_DIR)
