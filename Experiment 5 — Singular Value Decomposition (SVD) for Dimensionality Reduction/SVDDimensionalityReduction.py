"""
Experiment 5: Singular Value Decomposition

Dimensionality reduction using Truncated SVD
and classification using Logistic Regression.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer

from sklearn.decomposition import TruncatedSVD

from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression

from sklearn.pipeline import Pipeline

from sklearn.model_selection import (
    train_test_split,
    RepeatedStratifiedKFold,
    cross_val_score
)

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)


# 1. Configuration

SEED = 42

DIMENSIONS = [
    1, 2, 3, 4, 5,
    6, 7, 8, 9, 10,
    15, 20, 25, 30
]

OUTPUT_DIR = Path("outputs")

OUTPUT_DIR.mkdir(exist_ok=True)

print("=" * 65)
print("SINGULAR VALUE DECOMPOSITION")
print("=" * 65)


# 2. Load dataset

dataset = load_breast_cancer()

X = dataset.data

y = dataset.target

feature_names = dataset.feature_names

class_names = dataset.target_names

print("\nDataset Information")

print("Total Samples:", X.shape[0])

print("Original Features:", X.shape[1])

print("Target Classes:", class_names)

print("Class Distribution:", np.bincount(y))


# 3. Split dataset

X_train, X_test, y_train, y_test = (
    train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=SEED,
        stratify=y
    )
)

print("\nTraining Samples:", len(X_train))

print("Testing Samples:", len(X_test))


# 4. Cross-validation configuration

cv = RepeatedStratifiedKFold(
    n_splits=5,
    n_repeats=3,
    random_state=SEED
)


# 5. Baseline Logistic Regression

baseline = Pipeline([

    ("scaler", StandardScaler()),

    ("classifier", LogisticRegression(
        max_iter=5000,
        solver="lbfgs",
        random_state=SEED
    ))

])

baseline_scores = cross_val_score(
    baseline,
    X_train,
    y_train,
    scoring="accuracy",
    cv=cv,
    n_jobs=1,
    error_score="raise"
)

print("\nBaseline Cross-Validation Accuracy:")

print(
    f"{baseline_scores.mean() * 100:.4f}%"
)


# 6. Create SVD classification pipeline

def create_pipeline(n_components):

    return Pipeline([

        ("scaler", StandardScaler()),

        ("svd", TruncatedSVD(
            n_components=n_components,
            algorithm="randomized",
            n_iter=7,
            random_state=SEED
        )),

        ("classifier", LogisticRegression(
            max_iter=5000,
            solver="lbfgs",
            random_state=SEED
        ))

    ])


# 7. Evaluate different dimensions

results = []

all_scores = []

score_labels = []

individual_scores = []

for index, score in enumerate(
    baseline_scores, start=1
):

    individual_scores.append({
        "Configuration": "Baseline",
        "CV_Split": index,
        "Accuracy": score
    })

all_scores.append(baseline_scores * 100)

score_labels.append("Baseline")

print("\nEvaluating SVD Components")

print("-" * 65)

for n_components in DIMENSIONS:

    model = create_pipeline(n_components)

    scores = cross_val_score(
        model,
        X_train,
        y_train,
        scoring="accuracy",
        cv=cv,
        n_jobs=1,
        error_score="raise"
    )

    mean_accuracy = scores.mean()

    std_accuracy = scores.std()

    reduction = (
        (X.shape[1] - n_components)
        / X.shape[1]
    ) * 100

    results.append({

        "Components": n_components,

        "Mean_Accuracy": mean_accuracy,

        "Std_Accuracy": std_accuracy,

        "Feature_Reduction_Percent": reduction

    })

    all_scores.append(scores * 100)

    score_labels.append(str(n_components))

    for index, score in enumerate(
        scores, start=1
    ):

        individual_scores.append({

            "Configuration": str(n_components),

            "CV_Split": index,

            "Accuracy": score

        })

    print(

        f"Components: {n_components:2d} | "

        f"Accuracy: {mean_accuracy * 100:.4f}% | "

        f"Std: {std_accuracy * 100:.4f}%"

    )


# 8. Save comparison results

results_df = pd.DataFrame(results)

results_df.to_csv(

    OUTPUT_DIR / "svd_comparison.csv",

    index=False

)

pd.DataFrame(individual_scores).to_csv(

    OUTPUT_DIR / "cross_validation_scores.csv",

    index=False

)

print("\nSVD Comparison Table")

print(results_df.to_string(index=False))


# 9. Box-and-whisker plot

plt.figure(figsize=(14, 7))

plt.boxplot(

    all_scores,

    showmeans=True,

    patch_artist=True

)

plt.xticks(

    range(1, len(score_labels) + 1),

    score_labels,

    rotation=45

)

plt.xlabel("Number of SVD Components")

plt.ylabel("Cross-Validation Accuracy (%)")

plt.title(
    "SVD Dimensions vs Accuracy Distribution"
)

plt.grid(axis="y", alpha=0.3)

plt.tight_layout()

plt.savefig(

    OUTPUT_DIR / "svd_accuracy_boxplot.png",

    dpi=150

)

plt.close()


# 10. Mean accuracy comparison

plt.figure(figsize=(10, 6))

plt.errorbar(

    results_df["Components"],

    results_df["Mean_Accuracy"] * 100,

    yerr=results_df["Std_Accuracy"] * 100,

    marker="o",

    capsize=4,

    label="SVD + Logistic Regression"

)

plt.axhline(

    baseline_scores.mean() * 100,

    linestyle="--",

    label="Baseline Logistic Regression"

)

plt.xlabel("Number of Components")

plt.ylabel("Mean CV Accuracy (%)")

plt.title("Mean Classification Accuracy")

plt.legend()

plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(

    OUTPUT_DIR / "mean_accuracy_comparison.png",

    dpi=150

)

plt.close()


# 11. Select best number of components

best_result = results_df.sort_values(

    by=["Mean_Accuracy", "Components"],

    ascending=[False, True]

).iloc[0]

best_components = int(
    best_result["Components"]
)

print("\nBest SVD Configuration")

print("Components:", best_components)

print(

    "Mean CV Accuracy:",

    f"{best_result['Mean_Accuracy'] * 100:.4f}%"

)

print(

    "Feature Reduction:",

    f"{best_result['Feature_Reduction_Percent']:.2f}%"

)


# 12. Train final SVD model

final_model = create_pipeline(
    best_components
)

final_model.fit(X_train, y_train)

y_pred = final_model.predict(X_test)

test_accuracy = accuracy_score(
    y_test,
    y_pred
)

print(

    "\nSVD Model Testing Accuracy:",

    f"{test_accuracy * 100:.4f}%"

)


# 13. Evaluate baseline on test data

baseline.fit(X_train, y_train)

baseline_predictions = baseline.predict(
    X_test
)

baseline_test_accuracy = accuracy_score(

    y_test,

    baseline_predictions

)

print(

    "Baseline Testing Accuracy:",

    f"{baseline_test_accuracy * 100:.4f}%"

)


# 14. Final model comparison

final_comparison = pd.DataFrame([

    {

        "Model": "Baseline Logistic Regression",

        "Features": X.shape[1],

        "CV_Accuracy": baseline_scores.mean(),

        "Test_Accuracy": baseline_test_accuracy

    },

    {

        "Model": "SVD + Logistic Regression",

        "Features": best_components,

        "CV_Accuracy": best_result["Mean_Accuracy"],

        "Test_Accuracy": test_accuracy

    }

])

final_comparison.to_csv(

    OUTPUT_DIR / "final_model_comparison.csv",

    index=False

)

print("\nFinal Model Comparison")

print(final_comparison.to_string(index=False))


# 15. Classification report

report = classification_report(

    y_test,

    y_pred,

    labels=[0, 1],

    target_names=class_names,

    zero_division=0

)

print("\nClassification Report")

print(report)

with open(

    OUTPUT_DIR / "classification_report.txt",

    "w",

    encoding="utf-8"

) as file:

    file.write(report)


# 16. Confusion matrix

cm = confusion_matrix(

    y_test,

    y_pred,

    labels=[0, 1]

)

print("\nConfusion Matrix")

print(cm)

display = ConfusionMatrixDisplay(

    confusion_matrix=cm,

    display_labels=class_names

)

display.plot(cmap="Blues")

plt.title("SVD Classification Confusion Matrix")

plt.tight_layout()

plt.savefig(

    OUTPUT_DIR / "confusion_matrix.png",

    dpi=150

)

plt.close()


# 17. Analyze singular values

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(
    X_train
)

full_svd = TruncatedSVD(

    n_components=X.shape[1],

    algorithm="randomized",

    n_iter=7,

    random_state=SEED

)

full_svd.fit(X_train_scaled)

singular_values = full_svd.singular_values_

variance_ratio = (
    full_svd.explained_variance_ratio_
)

cumulative_variance = np.cumsum(
    variance_ratio
)

singular_df = pd.DataFrame({

    "Component": np.arange(
        1, len(singular_values) + 1
    ),

    "Singular_Value": singular_values,

    "Explained_Variance_Ratio": variance_ratio,

    "Cumulative_Explained_Variance":
        cumulative_variance

})

singular_df.to_csv(

    OUTPUT_DIR / "singular_values.csv",

    index=False

)


# 18. Singular value plot

plt.figure(figsize=(9, 5))

plt.plot(

    singular_df["Component"],

    singular_values,

    marker="o"

)

plt.xlabel("Component")

plt.ylabel("Singular Value")

plt.title("Singular Value Distribution")

plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(

    OUTPUT_DIR / "singular_values.png",

    dpi=150

)

plt.close()


# 19. Explained variance plot

plt.figure(figsize=(9, 5))

plt.plot(

    singular_df["Component"],

    cumulative_variance * 100,

    marker="o"

)

plt.axhline(

    95,

    linestyle="--",

    label="95% Variance"

)

plt.xlabel("Number of Components")

plt.ylabel("Cumulative Explained Variance (%)")

plt.title("SVD Explained Variance")

plt.legend()

plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(

    OUTPUT_DIR / "explained_variance.png",

    dpi=150

)

plt.close()


# 20. Generate reduced training dataset

selected_scaler = final_model.named_steps[
    "scaler"
]

selected_svd = final_model.named_steps[
    "svd"
]

X_train_reduced = selected_svd.transform(

    selected_scaler.transform(X_train)

)

reduced_df = pd.DataFrame(

    X_train_reduced,

    columns=[

        f"Component_{i + 1}"

        for i in range(best_components)

    ]

)

reduced_df["Target"] = y_train

reduced_df.to_csv(

    OUTPUT_DIR / "reduced_training_dataset.csv",

    index=False

)

print("\nOriginal Training Shape:", X_train.shape)

print("Reduced Training Shape:", X_train_reduced.shape)


# 21. Two-dimensional visualization

svd_2d = TruncatedSVD(

    n_components=2,

    n_iter=7,

    random_state=SEED

)

X_2d = svd_2d.fit_transform(
    X_train_scaled
)

plt.figure(figsize=(9, 6))

for label in [0, 1]:

    mask = y_train == label

    plt.scatter(

        X_2d[mask, 0],

        X_2d[mask, 1],

        label=class_names[label],

        alpha=0.7

    )

plt.xlabel("SVD Component 1")

plt.ylabel("SVD Component 2")

plt.title("Two-Dimensional SVD Representation")

plt.legend()

plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(

    OUTPUT_DIR / "svd_2d_visualization.png",

    dpi=150

)

plt.close()


# 22. Predict class of a test sample

sample = X_test[0:1]

predicted_class = final_model.predict(
    sample
)[0]

probabilities = final_model.predict_proba(
    sample
)[0]

print("\nSample Prediction")

print("Actual Class:", class_names[y_test[0]])

print("Predicted Class:", class_names[predicted_class])

for name, probability in zip(
    class_names, probabilities
):

    print(

        f"{name} Probability: "

        f"{probability * 100:.6f}%"

    )


# 23. Save test predictions

test_probabilities = final_model.predict_proba(
    X_test
)

prediction_df = pd.DataFrame({

    "Actual_Class": class_names[y_test],

    "Predicted_Class": class_names[y_pred],

    "Malignant_Probability": test_probabilities[:, 0],

    "Benign_Probability": test_probabilities[:, 1]

})

prediction_df.to_csv(

    OUTPUT_DIR / "test_predictions.csv",

    index=False

)


# 24. Final result

print("\n" + "=" * 65)

print("EXPERIMENT COMPLETED")

print("=" * 65)

print("Original Features:", X.shape[1])

print("Selected Components:", best_components)

print(

    "Feature Reduction:",

    f"{best_result['Feature_Reduction_Percent']:.2f}%"

)

print(

    "Best CV Accuracy:",

    f"{best_result['Mean_Accuracy'] * 100:.4f}%"

)

print(

    "SVD Test Accuracy:",

    f"{test_accuracy * 100:.4f}%"

)

print(

    "Baseline Test Accuracy:",

    f"{baseline_test_accuracy * 100:.4f}%"

)

print("Results saved in:", OUTPUT_DIR)
