"""
Experiment 3: Backpropagation Algorithm

Implementation from scratch using NumPy.

Dataset: XOR
Loss: Binary Crossentropy
Optimizer: Batch Gradient Descent
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# 1. Configuration

SEED = 42
EPOCHS = 10000

INPUT_SIZE = 2
HIDDEN_SIZE = 4
OUTPUT_SIZE = 1

BASELINE_LR = 0.5

LEARNING_RATES = [
    0.01,
    0.1,
    0.5,
    1.0,
    5.0
]

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

print("=" * 60)
print("BACKPROPAGATION ALGORITHM")
print("=" * 60)


# 2. XOR dataset

X = np.array([

    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]

], dtype=np.float64)

Y = np.array([

    [0],
    [1],
    [1],
    [0]

], dtype=np.float64)

print("\nInput Dataset:")

print(X)

print("\nExpected Output:")

print(Y)


# 3. Sigmoid activation function

def sigmoid(z):

    return np.exp(
        -np.logaddexp(0, -z)
    )


# 4. Sigmoid derivative

def sigmoid_derivative(a):

    return a * (1 - a)


# 5. Initialize weights and biases

def initialize_parameters():

    rng = np.random.default_rng(SEED)

    parameters = {

        "W1": rng.normal(

            0,

            1 / np.sqrt(INPUT_SIZE),

            (INPUT_SIZE, HIDDEN_SIZE)

        ),

        "b1": np.zeros(
            (1, HIDDEN_SIZE)
        ),

        "W2": rng.normal(

            0,

            1 / np.sqrt(HIDDEN_SIZE),

            (HIDDEN_SIZE, OUTPUT_SIZE)

        ),

        "b2": np.zeros(
            (1, OUTPUT_SIZE)
        )

    }

    return parameters


# 6. Forward propagation

def forward_propagation(X, parameters):

    W1 = parameters["W1"]
    b1 = parameters["b1"]

    W2 = parameters["W2"]
    b2 = parameters["b2"]

    Z1 = X @ W1 + b1

    A1 = sigmoid(Z1)

    Z2 = A1 @ W2 + b2

    A2 = sigmoid(Z2)

    cache = {

        "Z1": Z1,
        "A1": A1,
        "Z2": Z2,
        "A2": A2

    }

    return A2, cache


# 7. Binary Crossentropy loss

def compute_loss(Y, logits):

    loss = np.mean(

        np.logaddexp(0, logits)
        - Y * logits

    )

    return float(loss)


# 8. Backward propagation

def backward_propagation(
    X,
    Y,
    parameters,
    cache
):

    m = X.shape[0]

    W2 = parameters["W2"]

    A1 = cache["A1"]
    A2 = cache["A2"]

    # Output layer gradients

    dZ2 = A2 - Y

    dW2 = (A1.T @ dZ2) / m

    db2 = np.sum(

        dZ2,

        axis=0,

        keepdims=True

    ) / m

    # Hidden layer gradients

    dZ1 = (

        dZ2 @ W2.T

    ) * sigmoid_derivative(A1)

    dW1 = (X.T @ dZ1) / m

    db1 = np.sum(

        dZ1,

        axis=0,

        keepdims=True

    ) / m

    gradients = {

        "W1": dW1,
        "b1": db1,
        "W2": dW2,
        "b2": db2

    }

    return gradients


# 9. Update weights and biases

def update_parameters(
    parameters,
    gradients,
    learning_rate
):

    for name in parameters:

        parameters[name] -= (

            learning_rate
            * gradients[name]

        )

    return parameters


# 10. Generate predictions

def predict(X, parameters):

    probabilities, _ = (

        forward_propagation(
            X,
            parameters
        )

    )

    predictions = (

        probabilities >= 0.5

    ).astype(int)

    return predictions, probabilities


# 11. Calculate accuracy

def calculate_accuracy(Y, predictions):

    return float(

        np.mean(Y == predictions) * 100

    )


# 12. Gradient checking

def gradient_check(
    X,
    Y,
    parameters,
    epsilon=1e-5
):

    _, cache = forward_propagation(
        X,
        parameters
    )

    analytical = backward_propagation(

        X,
        Y,
        parameters,
        cache

    )

    analytical_values = []
    numerical_values = []

    for name in parameters:

        for index in np.ndindex(

            parameters[name].shape

        ):

            original = parameters[name][index]

            # Positive perturbation

            parameters[name][index] = (

                original + epsilon

            )

            _, cache_plus = (

                forward_propagation(
                    X,
                    parameters
                )

            )

            loss_plus = compute_loss(

                Y,
                cache_plus["Z2"]

            )

            # Negative perturbation

            parameters[name][index] = (

                original - epsilon

            )

            _, cache_minus = (

                forward_propagation(
                    X,
                    parameters
                )

            )

            loss_minus = compute_loss(

                Y,
                cache_minus["Z2"]

            )

            # Restore original parameter

            parameters[name][index] = original

            numerical_gradient = (

                loss_plus - loss_minus

            ) / (2 * epsilon)

            numerical_values.append(
                numerical_gradient
            )

            analytical_values.append(

                analytical[name][index]

            )

    analytical_values = np.array(
        analytical_values
    )

    numerical_values = np.array(
        numerical_values
    )

    numerator = np.linalg.norm(

        analytical_values
        - numerical_values

    )

    denominator = (

        np.linalg.norm(analytical_values)

        + np.linalg.norm(numerical_values)

        + 1e-12

    )

    relative_error = numerator / denominator

    return float(relative_error)


# 13. Verify analytical gradients

initial_parameters = initialize_parameters()

gradient_error = gradient_check(

    X,
    Y,
    initial_parameters

)

gradient_passed = gradient_error < 1e-6

gradient_message = (

    "GRADIENT CHECK PASSED"

    if gradient_passed

    else "GRADIENT CHECK FAILED"

)

print("\nGradient Checking:")

print(
    f"Relative Error: {gradient_error:.10e}"
)

print(gradient_message)

with open(

    OUTPUT_DIR / "gradient_check.txt",

    "w",

    encoding="utf-8"

) as file:

    file.write(

        f"Relative Error: "
        f"{gradient_error:.10e}\n"

        f"{gradient_message}\n"

    )

if not gradient_passed:

    raise RuntimeError(
        "Gradient checking failed."
    )


# 14. Neural network training

def train_network(
    X,
    Y,
    learning_rate,
    epochs
):

    parameters = initialize_parameters()

    losses = []

    for epoch in range(epochs):

        # Forward propagation

        _, cache = forward_propagation(

            X,
            parameters

        )

        # Backward propagation

        gradients = backward_propagation(

            X,
            Y,
            parameters,
            cache

        )

        # Update parameters

        parameters = update_parameters(

            parameters,
            gradients,
            learning_rate

        )

        # Calculate loss after the update

        _, updated_cache = (

            forward_propagation(
                X,
                parameters
            )

        )

        loss = compute_loss(

            Y,
            updated_cache["Z2"]

        )

        losses.append(loss)

        if (

            epoch == 0

            or (epoch + 1) % 1000 == 0

        ):

            print(

                f"Epoch {epoch + 1:5d}"
                f"/{epochs} | "

                f"Loss: {loss:.8f}"

            )

    predictions, probabilities = predict(

        X,
        parameters

    )

    accuracy = calculate_accuracy(

        Y,
        predictions

    )

    return {

        "parameters": parameters,

        "losses": losses,

        "predictions": predictions,

        "probabilities": probabilities,

        "accuracy": accuracy,

        "final_loss": losses[-1]

    }


# 15. Compare different learning rates

results = []

histories = {}

trained_models = {}

for learning_rate in LEARNING_RATES:

    print("\n" + "=" * 60)

    print(
        f"LEARNING RATE: {learning_rate}"
    )

    print("=" * 60)

    result = train_network(

        X,

        Y,

        learning_rate,

        EPOCHS

    )

    trained_models[learning_rate] = result

    histories[learning_rate] = result["losses"]

    results.append({

        "Learning_Rate": learning_rate,

        "Epochs": EPOCHS,

        "Final_Loss": result["final_loss"],

        "Accuracy_Percent": result["accuracy"]

    })

    print(

        f"Final Loss: "
        f"{result['final_loss']:.8f}"

    )

    print(

        f"Training Accuracy: "
        f"{result['accuracy']:.2f}%"

    )


# 16. Display comparison table

results_df = pd.DataFrame(results)

print("\n" + "=" * 60)

print("LEARNING RATE COMPARISON")

print("=" * 60)

print(

    results_df.to_string(

        index=False,

        float_format=lambda x: f"{x:.8f}"

    )

)

results_df.to_csv(

    OUTPUT_DIR / "learning_rate_results.csv",

    index=False

)


# 17. Baseline model results

baseline = trained_models[BASELINE_LR]

parameters = baseline["parameters"]

predictions = baseline["predictions"]

probabilities = baseline["probabilities"]

prediction_df = pd.DataFrame({

    "Input_1": X[:, 0].astype(int),

    "Input_2": X[:, 1].astype(int),

    "Actual": Y.flatten().astype(int),

    "Probability": probabilities.flatten(),

    "Predicted": predictions.flatten()

})

print("\n" + "=" * 60)

print("BASELINE XOR PREDICTIONS")

print("=" * 60)

print(

    prediction_df.to_string(

        index=False,

        float_format=lambda x: f"{x:.6f}"

    )

)

prediction_df.to_csv(

    OUTPUT_DIR / "xor_predictions.csv",

    index=False

)

print(

    f"\nBaseline Accuracy: "
    f"{baseline['accuracy']:.2f}%"

)


# 18. Display trained parameters

print("\nTrained Weights and Biases:")

for name, value in parameters.items():

    print(f"\n{name}:")

    print(value)

np.savez(

    OUTPUT_DIR / "trained_parameters.npz",

    **parameters

)


# 19. Baseline training loss graph

plt.figure(figsize=(9, 5))

plt.plot(

    range(1, EPOCHS + 1),

    baseline["losses"],

    label=f"Learning Rate = {BASELINE_LR}"

)

plt.xlabel("Epoch")

plt.ylabel("Binary Crossentropy Loss")

plt.title("Backpropagation Training Loss")

plt.legend()

plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(

    OUTPUT_DIR / "training_loss.png",

    dpi=150

)

plt.show()
plt.close()


# 20. Learning rate comparison graph

plt.figure(figsize=(10, 6))

for learning_rate, losses in histories.items():

    plt.plot(

        range(1, EPOCHS + 1),

        losses,

        label=f"LR = {learning_rate}"

    )

plt.xlabel("Epoch")

plt.ylabel("Binary Crossentropy Loss")

plt.title("Effect of Learning Rate on Training")

plt.legend()

plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(

    OUTPUT_DIR / "learning_rate_comparison.png",

    dpi=150

)

plt.show()
plt.close()


# 21. Accuracy comparison graph

plt.figure(figsize=(8, 5))

bars = plt.bar(

    results_df["Learning_Rate"].astype(str),

    results_df["Accuracy_Percent"]

)

plt.bar_label(

    bars,

    fmt="%.2f%%"

)

plt.xlabel("Learning Rate")

plt.ylabel("Training Accuracy (%)")

plt.title("Learning Rate vs Training Accuracy")

plt.ylim(0, 110)

plt.tight_layout()

plt.savefig(

    OUTPUT_DIR / "accuracy_comparison.png",

    dpi=150

)

plt.show()
plt.close()


# 22. Actual vs predicted XOR outputs

positions = np.arange(len(X))

labels = [

    "(0, 0)",

    "(0, 1)",

    "(1, 0)",

    "(1, 1)"

]

width = 0.35

plt.figure(figsize=(8, 5))

plt.bar(

    positions - width / 2,

    Y.flatten(),

    width,

    label="Actual"

)

plt.bar(

    positions + width / 2,

    probabilities.flatten(),

    width,

    label="Predicted Probability"

)

plt.xticks(positions, labels)

plt.xlabel("XOR Input")

plt.ylabel("Output")

plt.title("Actual vs Predicted XOR Output")

plt.legend()

plt.tight_layout()

plt.savefig(

    OUTPUT_DIR / "xor_predictions.png",

    dpi=150

)

plt.show()
plt.close()


# 23. Decision boundary visualization

x_values = np.linspace(-0.5, 1.5, 200)

y_values = np.linspace(-0.5, 1.5, 200)

xx, yy = np.meshgrid(

    x_values,

    y_values

)

grid = np.column_stack(

    [xx.ravel(), yy.ravel()]

)

grid_probabilities, _ = (

    forward_propagation(

        grid,

        parameters

    )

)

zz = grid_probabilities.reshape(xx.shape)

plt.figure(figsize=(7, 6))

contours = plt.contourf(

    xx,

    yy,

    zz,

    levels=np.linspace(0, 1, 21),

    cmap="coolwarm",

    alpha=0.7

)

if zz.min() < 0.5 < zz.max():

    plt.contour(

        xx,

        yy,

        zz,

        levels=[0.5],

        colors="black"

    )

plt.colorbar(

    contours,

    label="Predicted Probability"

)

for label in [0, 1]:

    mask = Y.flatten() == label

    plt.scatter(

        X[mask, 0],

        X[mask, 1],

        s=150,

        edgecolors="black",

        label=f"Class {label}"

    )

plt.xlabel("Input 1")

plt.ylabel("Input 2")

plt.title("XOR Neural Network Decision Boundary")

plt.legend()

plt.tight_layout()

plt.savefig(

    OUTPUT_DIR / "decision_boundary.png",

    dpi=150

)

plt.show()
plt.close()


# 24. Final result

print("\n" + "=" * 60)

print("EXPERIMENT COMPLETED")

print("=" * 60)

print("Learning Rates Tested:", len(LEARNING_RATES))

print("Total Trainable Parameters:", 17)

print("Baseline Learning Rate:", BASELINE_LR)

print(

    f"Baseline Final Loss: "
    f"{baseline['final_loss']:.8f}"

)

print(

    f"Baseline Training Accuracy: "
    f"{baseline['accuracy']:.2f}%"

)

print("Gradient Check:", gradient_message)

print("Results saved in:", OUTPUT_DIR)
