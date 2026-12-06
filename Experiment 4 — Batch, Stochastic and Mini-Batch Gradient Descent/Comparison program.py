"""
Experiment 4: Gradient Descent Comparison

Compares Batch, Stochastic and Mini-Batch
Gradient Descent.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from common import (
    OUTPUT_DIR,
    EPOCHS,
    LEARNING_RATE,
    BATCH_SIZE,
    load_dataset,
    compute_loss,
    predict_probability,
    predict,
    save_results
)

from BatchGradientDescent import (
    train_batch_gradient_descent
)

from StochasticGradientDescent import (
    train_stochastic_gradient_descent
)

from MiniBatchGradientDescent import (
    train_mini_batch_gradient_descent
)


# 1. Load dataset

data = load_dataset()

X_train = data["X_train"]

y_train = data["y_train"]

X_test = data["X_test"]

y_test = data["y_test"]

df = data["dataframe"]

scaler = data["scaler"]

print("=" * 65)

print("GRADIENT DESCENT ALGORITHM COMPARISON")

print("=" * 65)

print("Total samples:", len(df))

print("Training samples:", len(X_train))

print("Testing samples:", len(X_test))

print("Epochs:", EPOCHS)

print("Learning rate:", LEARNING_RATE)

print("Mini-batch size:", BATCH_SIZE)

print(

    "Initial loss:",

    compute_loss(
        X_train,
        y_train,
        0.0,
        0.0
    )

)


# 2. Visualize dataset

plt.figure(figsize=(9, 5))

for label in [0, 1]:

    subset = df[
        df["bought_insurance"] == label
    ]

    plt.scatter(

        subset["age"],

        subset["bought_insurance"],

        label=(
            "Purchased"
            if label == 1
            else "Not Purchased"
        ),

        alpha=0.8

    )

plt.xlabel("Age")

plt.ylabel("Insurance Purchase")

plt.yticks([0, 1])

plt.title("Life Insurance Dataset")

plt.legend()

plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(

    OUTPUT_DIR / "insurance_dataset.png",

    dpi=150

)

plt.close()


# 3. Define algorithms

algorithms = {

    "Batch GD":
        train_batch_gradient_descent,

    "Stochastic GD":
        train_stochastic_gradient_descent,

    "Mini-Batch GD":
        train_mini_batch_gradient_descent

}

file_names = {

    "Batch GD":
        "batch_gradient_descent",

    "Stochastic GD":
        "stochastic_gradient_descent",

    "Mini-Batch GD":
        "mini_batch_gradient_descent"

}


# 4. Train and evaluate all algorithms

models = {}

results = []

for name, train_function in algorithms.items():

    print("\n" + "=" * 65)

    print("TRAINING:", name)

    print("=" * 65)

    model = train_function(

        X_train,

        y_train,

        verbose=False

    )

    models[name] = model

    metrics = save_results(

        file_names[name],

        data,

        model

    )

    results.append({

        "Algorithm": name,

        **metrics

    })


# 5. Generate comparison table

results_df = pd.DataFrame(results)

print("\n" + "=" * 65)

print("FINAL COMPARISON")

print("=" * 65)

print(

    results_df.to_string(

        index=False,

        float_format=lambda x: f"{x:.6f}"

    )

)

results_df.to_csv(

    OUTPUT_DIR / "gradient_descent_comparison.csv",

    index=False

)


# 6. Compare training loss

plt.figure(figsize=(10, 6))

for name, model in models.items():

    plt.plot(

        range(1, EPOCHS + 1),

        model["loss_history"],

        label=name

    )

plt.xlabel("Epoch")

plt.ylabel("Binary Crossentropy Loss")

plt.title("Gradient Descent Loss Comparison")

plt.legend()

plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(

    OUTPUT_DIR / "loss_comparison.png",

    dpi=150

)

plt.close()


# 7. Compare classification accuracy

positions = np.arange(len(results_df))

width = 0.35

plt.figure(figsize=(9, 5))

train_bars = plt.bar(

    positions - width / 2,

    results_df["Training_Accuracy"] * 100,

    width,

    label="Training Accuracy"

)

test_bars = plt.bar(

    positions + width / 2,

    results_df["Testing_Accuracy"] * 100,

    width,

    label="Testing Accuracy"

)

plt.bar_label(
    train_bars,
    fmt="%.1f%%"
)

plt.bar_label(
    test_bars,
    fmt="%.1f%%"
)

plt.xticks(

    positions,

    results_df["Algorithm"]

)

plt.ylabel("Accuracy (%)")

plt.ylim(0, 115)

plt.title("Gradient Descent Accuracy Comparison")

plt.legend()

plt.tight_layout()

plt.savefig(

    OUTPUT_DIR / "accuracy_comparison.png",

    dpi=150

)

plt.close()


# 8. Compare parameter updates

plt.figure(figsize=(8, 5))

bars = plt.bar(

    results_df["Algorithm"],

    results_df["Updates"]

)

plt.bar_label(bars, fmt="%d")

plt.ylabel("Parameter Updates")

plt.title("Number of Gradient Updates")

plt.tight_layout()

plt.savefig(

    OUTPUT_DIR / "updates_comparison.png",

    dpi=150

)

plt.close()


# 9. Compare training time

plt.figure(figsize=(8, 5))

bars = plt.bar(

    results_df["Algorithm"],

    results_df["Training_Time_Seconds"]

)

plt.bar_label(

    bars,

    fmt="%.4f"

)

plt.ylabel("Training Time (Seconds)")

plt.title("Gradient Descent Training Time")

plt.tight_layout()

plt.savefig(

    OUTPUT_DIR / "training_time_comparison.png",

    dpi=150

)

plt.close()


# 10. Plot insurance prediction curves

ages = np.linspace(

    df["age"].min(),

    df["age"].max(),

    300

)

scaled_ages = scaler.transform(

    ages.reshape(-1, 1)

).ravel()

plt.figure(figsize=(10, 6))

plt.scatter(

    df["age"],

    df["bought_insurance"],

    label="Dataset Labels",

    color="black",

    alpha=0.5

)

for name, model in models.items():

    probabilities = predict_probability(

        scaled_ages,

        model["weight"],

        model["bias"]

    )

    plt.plot(

        ages,

        probabilities,

        label=name

    )

plt.axhline(

    0.5,

    linestyle="--",

    color="gray",

    label="Classification Threshold"

)

plt.xlabel("Age")

plt.ylabel("Purchase Probability")

plt.title("Insurance Purchase Prediction Curves")

plt.legend()

plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(

    OUTPUT_DIR / "prediction_curves.png",

    dpi=150

)

plt.close()


# 11. Generate sample predictions

sample_ages = np.array([

    20,
    25,
    30,
    35,
    40,
    45,
    50,
    60

])

scaled_samples = scaler.transform(

    sample_ages.reshape(-1, 1)

).ravel()

prediction_df = pd.DataFrame({

    "Age": sample_ages

})

for name, model in models.items():

    probabilities = predict_probability(

        scaled_samples,

        model["weight"],

        model["bias"]

    )

    predictions = predict(

        scaled_samples,

        model["weight"],

        model["bias"]

    )

    prediction_df[
        f"{name}_Probability"
    ] = probabilities

    prediction_df[
        f"{name}_Prediction"
    ] = predictions

print("\nSample Insurance Predictions:")

print(

    prediction_df.to_string(

        index=False,

        float_format=lambda x: f"{x:.4f}"

    )

)

prediction_df.to_csv(

    OUTPUT_DIR / "sample_predictions.csv",

    index=False

)


# 12. Final result

print("\n" + "=" * 65)

print("EXPERIMENT COMPLETED")

print("=" * 65)

print("Algorithms Compared:", len(algorithms))

print("Results saved in:", OUTPUT_DIR)
