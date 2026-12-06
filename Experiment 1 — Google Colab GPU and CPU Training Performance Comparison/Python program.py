"""
Experiment 1: Google Colab GPU and CPU Comparison

Dataset: MNIST
Framework: TensorFlow and Keras
"""

from pathlib import Path
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf

from tensorflow import keras
from tensorflow.keras import layers


# 1. Configuration

SEED = 42
EPOCHS = 5
BATCH_SIZE = 128
LEARNING_RATE = 0.001

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

keras.utils.set_random_seed(SEED)

print("=" * 60)
print("CPU VS GPU TRAINING PERFORMANCE")
print("=" * 60)

print("TensorFlow Version:", tf.__version__)


# 2. Detect available hardware

gpus = tf.config.list_physical_devices("GPU")
cpus = tf.config.list_physical_devices("CPU")

print("\nAvailable CPUs:", cpus)
print("Available GPUs:", gpus)

if gpus:
    print("GPU acceleration is available.")
else:
    print("GPU unavailable. CPU experiment only.")


# 3. Load MNIST dataset

(x_all, y_all), (x_test, y_test) = (
    keras.datasets.mnist.load_data()
)

print("\nOriginal Dataset Shapes:")
print("Training:", x_all.shape)
print("Testing:", x_test.shape)


# 4. Data preprocessing

x_all = x_all.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

rng = np.random.default_rng(SEED)

indices = rng.permutation(len(x_all))

validation_indices = indices[:10000]
training_indices = indices[10000:]

x_train = x_all[training_indices]
y_train = y_all[training_indices]

x_val = x_all[validation_indices]
y_val = y_all[validation_indices]

del x_all, y_all

print("\nPreprocessed Dataset Shapes:")
print("Training:", x_train.shape)
print("Validation:", x_val.shape)
print("Testing:", x_test.shape)


# 5. Visualize sample images

fig, axes = plt.subplots(
    2, 5, figsize=(12, 5)
)

for i, ax in enumerate(axes.flat):

    ax.imshow(x_train[i], cmap="gray")
    ax.set_title(f"Label: {y_train[i]}")
    ax.axis("off")

fig.suptitle("MNIST Sample Images")
fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "mnist_samples.png",
    dpi=150
)

plt.show()
plt.close(fig)


# 6. Define neural network

def build_model():

    model = keras.Sequential([

        keras.Input(shape=(28, 28)),

        layers.Flatten(),

        layers.Dense(
            512,
            activation="relu"
        ),

        layers.Dense(
            256,
            activation="relu"
        ),

        layers.Dense(
            10,
            activation="softmax"
        )

    ])

    return model


# 7. Generate identical initial weights

with tf.device("/CPU:0"):

    reference_model = build_model()

    initial_weights = [
        weight.copy()
        for weight in reference_model.get_weights()
    ]

    reference_model.summary()

    print(
        "\nTotal Parameters:",
        reference_model.count_params()
    )

del reference_model


# 8. Training function

def train_model(device_name, device_label):

    keras.backend.clear_session()
    keras.utils.set_random_seed(SEED)

    print("\n" + "=" * 60)
    print(f"TRAINING ON {device_label}")
    print("=" * 60)

    with tf.device(device_name):

        model = build_model()

        model.set_weights(initial_weights)

        model.compile(

            optimizer=keras.optimizers.Adam(
                learning_rate=LEARNING_RATE
            ),

            loss="sparse_categorical_crossentropy",

            metrics=["accuracy"]

        )

        start_time = time.perf_counter()

        history = model.fit(

            x_train,
            y_train,

            epochs=EPOCHS,

            batch_size=BATCH_SIZE,

            validation_data=(x_val, y_val),

            shuffle=False,

            verbose=1

        )

        training_time = (
            time.perf_counter() - start_time
        )

        test_loss, test_accuracy = model.evaluate(

            x_test,
            y_test,

            batch_size=BATCH_SIZE,

            verbose=0

        )

    result = {

        "Device": device_label,

        "Training_Time_Seconds": training_time,

        "Training_Accuracy": float(
            history.history["accuracy"][-1]
        ),

        "Validation_Accuracy": float(
            history.history["val_accuracy"][-1]
        ),

        "Test_Accuracy": float(test_accuracy),

        "Test_Loss": float(test_loss)

    }

    print(
        f"\nTraining Time: "
        f"{training_time:.2f} seconds"
    )

    print(
        f"Test Accuracy: "
        f"{test_accuracy * 100:.2f}%"
    )

    print(f"Test Loss: {test_loss:.6f}")

    return result, history.history


# 9. Train using CPU

cpu_result, cpu_history = train_model(
    "/CPU:0",
    "CPU"
)

results = [cpu_result]

histories = {
    "CPU": cpu_history
}


# 10. Train using GPU

if gpus:

    gpu_result, gpu_history = train_model(
        "/GPU:0",
        "GPU"
    )

    results.append(gpu_result)

    histories["GPU"] = gpu_history


# 11. Compare performance

results_df = pd.DataFrame(results)

print("\n" + "=" * 60)
print("PERFORMANCE COMPARISON")
print("=" * 60)

print(
    results_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)

results_df.to_csv(
    OUTPUT_DIR / "performance_comparison.csv",
    index=False
)


# 12. Calculate GPU speedup

if gpus:

    cpu_time = cpu_result[
        "Training_Time_Seconds"
    ]

    gpu_time = gpu_result[
        "Training_Time_Seconds"
    ]

    speedup = cpu_time / gpu_time

    reduction = (
        (cpu_time - gpu_time) / cpu_time
    ) * 100

    print(f"\nGPU Speedup: {speedup:.2f}x")

    print(
        f"Training Time Reduction: "
        f"{reduction:.2f}%"
    )

else:

    print(
        "\nGPU speedup cannot be calculated "
        "because no GPU was detected."
    )


# 13. Training time comparison graph

plt.figure(figsize=(7, 5))

bars = plt.bar(

    results_df["Device"],

    results_df["Training_Time_Seconds"]

)

plt.bar_label(bars, fmt="%.2f")

plt.xlabel("Processing Device")
plt.ylabel("Training Time (seconds)")
plt.title("CPU vs GPU Training Time")

plt.tight_layout()

plt.savefig(

    OUTPUT_DIR / "training_time_comparison.png",

    dpi=150

)

plt.show()
plt.close()


# 14. Accuracy comparison graph

plt.figure(figsize=(9, 6))

for device, history in histories.items():

    epochs = range(
        1, len(history["accuracy"]) + 1
    )

    plt.plot(

        epochs,

        history["accuracy"],

        marker="o",

        label=f"{device} Training"

    )

    plt.plot(

        epochs,

        history["val_accuracy"],

        linestyle="--",

        label=f"{device} Validation"

    )

plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("CPU vs GPU Accuracy")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(

    OUTPUT_DIR / "accuracy_comparison.png",

    dpi=150

)

plt.show()
plt.close()


# 15. Loss comparison graph

plt.figure(figsize=(9, 6))

for device, history in histories.items():

    epochs = range(
        1, len(history["loss"]) + 1
    )

    plt.plot(

        epochs,

        history["loss"],

        marker="o",

        label=f"{device} Training"

    )

    plt.plot(

        epochs,

        history["val_loss"],

        linestyle="--",

        label=f"{device} Validation"

    )

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("CPU vs GPU Loss")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(

    OUTPUT_DIR / "loss_comparison.png",

    dpi=150

)

plt.show()
plt.close()


# 16. Final result

print("\n" + "=" * 60)
print("EXPERIMENT COMPLETED")
print("=" * 60)

print("Results saved in:", OUTPUT_DIR)
