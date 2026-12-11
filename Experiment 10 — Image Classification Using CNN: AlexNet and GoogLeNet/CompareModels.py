"""
Compare AlexNet and GoogLeNet performance.
"""

import json

import pandas as pd
import matplotlib.pyplot as plt

from common import OUTPUT_DIR


# Load measured model results

def load_results(model_name):

    path = (

        OUTPUT_DIR /

        model_name.lower() /

        "results.json"

    )

    if not path.exists():

        raise FileNotFoundError(

            f"Results not found: {path}\n"

            f"Execute {model_name}.py first."

        )

    with open(

        path,

        "r",

        encoding="utf-8"

    ) as file:

        return json.load(file)


# Generate comparison chart

def plot_comparison(
    dataframe,
    column,
    title,
    ylabel,
    filename,
    percentage=False
):

    values = dataframe[column]

    if percentage:

        values = values * 100

    plt.figure(figsize=(8, 5))

    bars = plt.bar(

        dataframe["Model"],

        values,

        color=["steelblue", "darkorange"]

    )

    plt.bar_label(

        bars,

        fmt="%.2f"

    )

    plt.title(title)

    plt.ylabel(ylabel)

    plt.margins(y=0.2)

    plt.tight_layout()

    plt.savefig(

        OUTPUT_DIR / filename,

        dpi=150

    )

    plt.close()


# Compare validation accuracy histories

def plot_validation_accuracy():

    plt.figure(figsize=(10, 6))

    for model_name in ["AlexNet", "GoogLeNet"]:

        path = (

            OUTPUT_DIR /

            model_name.lower() /

            "training_history.csv"

        )

        history = pd.read_csv(path)

        plt.plot(

            history["Epoch"],

            history["val_accuracy"] * 100,

            marker="o",

            label=model_name

        )

    plt.xlabel("Epoch")

    plt.ylabel("Validation Accuracy (%)")

    plt.title("Validation Accuracy Comparison")

    plt.legend()

    plt.grid(alpha=0.3)

    plt.tight_layout()

    plt.savefig(

        OUTPUT_DIR /

        "validation_accuracy_comparison.png",

        dpi=150

    )

    plt.close()


# Main program

def main():

    alexnet_results = load_results("AlexNet")

    googlenet_results = load_results("GoogLeNet")

    # Check comparable training configurations

    configuration_keys = [

        "Training_Images",

        "Validation_Images",

        "Testing_Images",

        "Maximum_Epochs",

        "Batch_Size",

        "Learning_Rate",

        "Random_Seed",

        "TensorFlow_Version",

        "GPU_Count"

    ]

    for key in configuration_keys:

        if alexnet_results[key] != googlenet_results[key]:

            print(

                f"Warning: Different configurations "

                f"for {key}"

            )

    dataframe = pd.DataFrame([

        alexnet_results,

        googlenet_results

    ])

    dataframe.to_csv(

        OUTPUT_DIR / "model_comparison.csv",

        index=False

    )

    display_columns = [

        "Model",

        "Parameters",

        "Epochs_Completed",

        "Test_Accuracy",

        "Test_Loss",

        "Macro_Precision",

        "Macro_Recall",

        "Macro_F1",

        "Training_Time_Seconds"

    ]

    print("=" * 70)

    print("ALEXNET VS GOOGLENET")

    print("=" * 70)

    print(

        dataframe[display_columns]

        .to_string(index=False)

    )

    # Accuracy comparison

    plot_comparison(

        dataframe,

        "Test_Accuracy",

        "Test Accuracy Comparison",

        "Accuracy (%)",

        "accuracy_comparison.png",

        percentage=True

    )

    # Loss comparison

    plot_comparison(

        dataframe,

        "Test_Loss",

        "Test Loss Comparison",

        "Crossentropy Loss",

        "loss_comparison.png"

    )

    # Parameter comparison

    plot_comparison(

        dataframe,

        "Parameters",

        "Model Parameter Comparison",

        "Number of Parameters",

        "parameter_comparison.png"

    )

    # Training time comparison

    plot_comparison(

        dataframe,

        "Training_Time_Seconds",

        "Training Time Comparison",

        "Seconds",

        "training_time_comparison.png"

    )

    # F1 score comparison

    plot_comparison(

        dataframe,

        "Macro_F1",

        "Macro F1 Score Comparison",

        "F1 Score (%)",

        "f1_comparison.png",

        percentage=True

    )

    plot_validation_accuracy()

    print("\nComparison reports saved in:", OUTPUT_DIR)


if __name__ == "__main__":

    main()
