"""
Experiment 6: Denoising Autoencoder

Reconstructing clean MNIST images
from noisy images using a convolutional
autoencoder.
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf

from tensorflow.keras import layers, Model
from tensorflow.keras.datasets import mnist
from tensorflow.keras.callbacks import EarlyStopping


# 1. Configuration

SEED = 42
NOISE_FACTOR = 0.4
EPOCHS = 30
BATCH_SIZE = 128
LEARNING_RATE = 0.001

tf.keras.utils.set_random_seed(SEED)

rng = np.random.default_rng(SEED)

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

print("=" * 65)
print("DENOISING AUTOENCODER USING MNIST")
print("=" * 65)


# 2. Load MNIST dataset

(X_train_full, _), (X_test, _) = mnist.load_data()

print("\nOriginal Training Shape:", X_train_full.shape)
print("Original Testing Shape:", X_test.shape)


# 3. Normalize and reshape images

def preprocess(images):

    images = images.astype("float32") / 255.0

    return images.reshape(-1, 28, 28, 1)


X_train_full = preprocess(X_train_full)
X_test = preprocess(X_test)


# 4. Create training and validation sets

indices = rng.permutation(len(X_train_full))

X_val = X_train_full[indices[:6000]]

X_train = X_train_full[indices[6000:]]

print("\nTraining Samples:", len(X_train))
print("Validation Samples:", len(X_val))
print("Testing Samples:", len(X_test))


# 5. Generate noisy images

def add_noise(images):

    noise = rng.normal(
        loc=0.0,
        scale=1.0,
        size=images.shape
    ).astype("float32")

    noisy_images = images + NOISE_FACTOR * noise

    return np.clip(
        noisy_images,
        0.0,
        1.0
    ).astype("float32")


X_train_noisy = add_noise(X_train)
X_val_noisy = add_noise(X_val)
X_test_noisy = add_noise(X_test)

print("\nGaussian Noise Added Successfully")


# 6. Visualize original and noisy images

n = 10

plt.figure(figsize=(15, 4))

for i in range(n):

    plt.subplot(2, n, i + 1)

    plt.imshow(
        X_test[i].squeeze(),
        cmap="gray"
    )

    if i == 0:
        plt.ylabel("Original")

    plt.xticks([])
    plt.yticks([])

    plt.subplot(2, n, i + n + 1)

    plt.imshow(
        X_test_noisy[i].squeeze(),
        cmap="gray"
    )

    if i == 0:
        plt.ylabel("Noisy")

    plt.xticks([])
    plt.yticks([])

plt.suptitle("Original and Noisy MNIST Images")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "original_vs_noisy.png",
    dpi=150
)

plt.close()


# 7. Construct encoder

encoder_input = layers.Input(
    shape=(28, 28, 1),
    name="encoder_input"
)

x = layers.Conv2D(
    32,
    (3, 3),
    activation="relu",
    padding="same"
)(encoder_input)

x = layers.MaxPooling2D(
    (2, 2),
    padding="same"
)(x)

x = layers.Conv2D(
    16,
    (3, 3),
    activation="relu",
    padding="same"
)(x)

x = layers.MaxPooling2D(
    (2, 2),
    padding="same"
)(x)

latent = layers.Conv2D(
    4,
    (3, 3),
    activation="relu",
    padding="same",
    name="latent_representation"
)(x)

encoder = Model(
    encoder_input,
    latent,
    name="encoder"
)


# 8. Construct decoder

decoder_input = layers.Input(
    shape=(7, 7, 4),
    name="decoder_input"
)

x = layers.Conv2D(
    16,
    (3, 3),
    activation="relu",
    padding="same"
)(decoder_input)

x = layers.UpSampling2D(
    (2, 2)
)(x)

x = layers.Conv2D(
    32,
    (3, 3),
    activation="relu",
    padding="same"
)(x)

x = layers.UpSampling2D(
    (2, 2)
)(x)

decoder_output = layers.Conv2D(
    1,
    (3, 3),
    activation="sigmoid",
    padding="same",
    name="reconstructed_image"
)(x)

decoder = Model(
    decoder_input,
    decoder_output,
    name="decoder"
)


# 9. Construct complete autoencoder

autoencoder_input = layers.Input(
    shape=(28, 28, 1),
    name="noisy_image"
)

encoded_image = encoder(autoencoder_input)

reconstructed_image = decoder(encoded_image)

autoencoder = Model(
    autoencoder_input,
    reconstructed_image,
    name="denoising_autoencoder"
)


# 10. Compile model

autoencoder.compile(

    optimizer=tf.keras.optimizers.Adam(
        learning_rate=LEARNING_RATE
    ),

    loss="mse",

    metrics=["mae"]

)

print("\nEncoder Architecture")
encoder.summary()

print("\nDecoder Architecture")
decoder.summary()

print("\nAutoencoder Architecture")
autoencoder.summary()

with open(
    OUTPUT_DIR / "model_summary.txt",
    "w",
    encoding="utf-8"
) as file:

    for model in [encoder, decoder, autoencoder]:

        model.summary(
            print_fn=lambda line: file.write(
                line + "\n"
            )
        )


# 11. Early stopping

early_stopping = EarlyStopping(

    monitor="val_loss",

    patience=5,

    restore_best_weights=True

)


# 12. Train denoising autoencoder

print("\nTraining Autoencoder")

history = autoencoder.fit(

    X_train_noisy,

    X_train,

    validation_data=(
        X_val_noisy,
        X_val
    ),

    epochs=EPOCHS,

    batch_size=BATCH_SIZE,

    shuffle=True,

    callbacks=[early_stopping],

    verbose=1

)


# 13. Save training history

history_df = pd.DataFrame(history.history)

history_df.index += 1

history_df.index.name = "Epoch"

history_df.to_csv(
    OUTPUT_DIR / "training_history.csv"
)


# 14. Plot training and validation loss

plt.figure(figsize=(9, 5))

plt.plot(
    history_df.index,
    history_df["loss"],
    label="Training Loss"
)

plt.plot(
    history_df.index,
    history_df["val_loss"],
    label="Validation Loss"
)

plt.xlabel("Epoch")
plt.ylabel("Mean Squared Error")
plt.title("Autoencoder Training Loss")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "training_loss.png",
    dpi=150
)

plt.close()


# 15. Reconstruct test images

reconstructed_images = autoencoder.predict(

    X_test_noisy,

    batch_size=BATCH_SIZE,

    verbose=1

)

assert reconstructed_images.shape == X_test.shape

print("\nReconstructed Image Shape:")

print(reconstructed_images.shape)


# 16. Evaluation metrics

def calculate_metrics(original, predicted):

    difference = original - predicted

    mse = float(
        np.mean(np.square(difference))
    )

    mae = float(
        np.mean(np.abs(difference))
    )

    psnr = float(
        10 * np.log10(
            1.0 / max(mse, 1e-12)
        )
    )

    ssim_values = tf.image.ssim(
        original,
        predicted,
        max_val=1.0
    )

    ssim = float(
        tf.reduce_mean(ssim_values).numpy()
    )

    return {

        "MSE": mse,

        "MAE": mae,

        "PSNR_dB": psnr,

        "SSIM": ssim

    }


noisy_metrics = calculate_metrics(
    X_test,
    X_test_noisy
)

reconstructed_metrics = calculate_metrics(
    X_test,
    reconstructed_images
)

metrics_df = pd.DataFrame([

    {
        "Image_Type": "Noisy",
        **noisy_metrics
    },

    {
        "Image_Type": "Reconstructed",
        **reconstructed_metrics
    }

])

print("\nReconstruction Quality Comparison")

print(
    metrics_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)

metrics_df.to_csv(

    OUTPUT_DIR / "reconstruction_metrics.csv",

    index=False

)


# 17. Calculate reconstruction improvement

mse_improvement = (

    (
        noisy_metrics["MSE"]
        - reconstructed_metrics["MSE"]
    )

    / max(noisy_metrics["MSE"], 1e-12)

) * 100

print(

    "\nMSE Improvement:",

    f"{mse_improvement:.2f}%"

)


# 18. Visualize reconstructed images

plt.figure(figsize=(15, 6))

image_groups = [

    ("Original", X_test),

    ("Noisy", X_test_noisy),

    ("Reconstructed", reconstructed_images)

]

for row, (name, images) in enumerate(image_groups):

    for i in range(n):

        plt.subplot(
            3,
            n,
            row * n + i + 1
        )

        plt.imshow(
            images[i].squeeze(),
            cmap="gray",
            vmin=0,
            vmax=1
        )

        if i == 0:
            plt.ylabel(name)

        plt.xticks([])
        plt.yticks([])

plt.suptitle("Denoising Autoencoder Reconstruction")

plt.tight_layout()

plt.savefig(

    OUTPUT_DIR / "image_reconstruction.png",

    dpi=150

)

plt.close()


# 19. Visualize reconstruction errors

errors = np.abs(
    X_test - reconstructed_images
)

plt.figure(figsize=(15, 3))

for i in range(n):

    plt.subplot(1, n, i + 1)

    plt.imshow(
        errors[i].squeeze(),
        cmap="hot",
        vmin=0,
        vmax=1
    )

    plt.axis("off")

plt.suptitle("Absolute Reconstruction Error")

plt.tight_layout()

plt.savefig(

    OUTPUT_DIR / "reconstruction_error.png",

    dpi=150

)

plt.close()


# 20. Generate metric comparison plots

for metric in ["MSE", "MAE", "PSNR_dB", "SSIM"]:

    plt.figure(figsize=(7, 5))

    bars = plt.bar(

        metrics_df["Image_Type"],

        metrics_df[metric]

    )

    plt.bar_label(
        bars,
        fmt="%.4f"
    )

    plt.ylabel(metric)

    plt.title(f"{metric} Comparison")

    plt.margins(y=0.2)

    plt.tight_layout()

    plt.savefig(

        OUTPUT_DIR / f"{metric.lower()}_comparison.png",

        dpi=150

    )

    plt.close()


# 21. Visualize latent representation

latent_images = encoder.predict(

    X_test_noisy[:10],

    verbose=0

)

print("\nLatent Representation Shape:")

print(latent_images.shape)

plt.figure(figsize=(12, 5))

for channel in range(4):

    plt.subplot(1, 4, channel + 1)

    plt.imshow(

        latent_images[0, :, :, channel],

        cmap="viridis"

    )

    plt.title(f"Channel {channel + 1}")

    plt.axis("off")

plt.suptitle("Latent Feature Maps")

plt.tight_layout()

plt.savefig(

    OUTPUT_DIR / "latent_representation.png",

    dpi=150

)

plt.close()


# 22. Save trained models

autoencoder.save(

    OUTPUT_DIR / "denoising_autoencoder.keras"

)

encoder.save(

    OUTPUT_DIR / "encoder.keras"

)

decoder.save(

    OUTPUT_DIR / "decoder.keras"

)


# 23. Save experiment summary

summary = {

    "training_samples": len(X_train),

    "validation_samples": len(X_val),

    "testing_samples": len(X_test),

    "noise_factor": NOISE_FACTOR,

    "epochs_completed": len(history_df),

    "best_validation_loss": float(
        history_df["val_loss"].min()
    ),

    "trainable_parameters": autoencoder.count_params(),

    "original_input_values": 784,

    "latent_values": 196,

    "representation_reduction_percent": 75.0,

    "noisy_metrics": noisy_metrics,

    "reconstructed_metrics": reconstructed_metrics,

    "mse_improvement_percent": mse_improvement

}

with open(

    OUTPUT_DIR / "experiment_summary.json",

    "w",

    encoding="utf-8"

) as file:

    json.dump(
        summary,
        file,
        indent=4
    )


# 24. Final result

print("\n" + "=" * 65)

print("EXPERIMENT COMPLETED")

print("=" * 65)

print("Training Samples:", len(X_train))

print("Validation Samples:", len(X_val))

print("Testing Samples:", len(X_test))

print("Epochs Completed:", len(history_df))

print("Trainable Parameters:", autoencoder.count_params())

print("Original Input Values: 784")

print("Latent Representation Values: 196")

print("Representation Reduction: 75%")

print(

    "MSE Improvement:",

    f"{mse_improvement:.2f}%"

)

print("Results saved in:", OUTPUT_DIR)
