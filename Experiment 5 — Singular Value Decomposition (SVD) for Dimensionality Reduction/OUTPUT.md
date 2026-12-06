# Experiment 5: Singular Value Decomposition - Output

## Execution Environment

- Programming Language: Python
- Libraries: NumPy, Pandas, Matplotlib, Scikit-learn
- Dataset: Breast Cancer Wisconsin Diagnostic
- Algorithm: Truncated SVD
- Classifier: Logistic Regression
- Reference Scikit-learn Version: 1.8.0

## Dataset Information

| Property | Value |
|----------|-------|
| Total samples | 569 |
| Original features | 30 |
| Training samples | 455 |
| Testing samples | 114 |
| Target classes | 2 |

## Cross-Validation Configuration

| Parameter | Value |
|-----------|-------|
| Folds | 5 |
| Repetitions | 3 |
| Scores per configuration | 15 |
| Random seed | 42 |

## Reference Accuracy Comparison

| Components | Mean CV Accuracy | Standard Deviation (pp) |
|------------|------------------|-------------------------|
| 1 | 91.5751% | 2.2934 |
| 2 | 95.5311% | 2.0249 |
| 3 | 95.6777% | 1.6770 |
| 4 | 96.7766% | 1.3588 |
| 5 | 97.6557% | 0.7890 |
| 6 | 97.5824% | 0.9150 |
| 7 | 97.4359% | 0.8668 |
| 8 | 97.5092% | 1.0204 |
| 9 | 97.6557% | 0.9719 |
| 10 | 97.8022% | 0.9829 |
| 15 | 97.6557% | 0.9719 |
| 20 | 97.5092% | 1.0204 |
| 25 | 97.3626% | 0.9664 |
| 30 | 97.2894% | 0.9719 |
| Baseline | 97.2894% | 0.9719 |

These are reference results from a
previous test of the core model workflow.

Reproduce them by executing the complete
program in the local environment.

## Box-and-Whisker Plot

![Accuracy Distribution](./outputs/svd_accuracy_boxplot.png)

## Mean Accuracy Comparison

![Mean Accuracy](./outputs/mean_accuracy_comparison.png)

## Best Configuration

| Property | Reference Value |
|----------|-----------------|
| Original features | 30 |
| Selected components | 10 |
| Mean CV accuracy | 97.8022% |
| Feature reduction | 66.67% |
| Testing accuracy | 97.3684% |

## Final Model Comparison

| Model | Features | Testing Accuracy |
|-------|----------|------------------|
| Baseline Logistic Regression | 30 | 98.2456% |
| SVD + Logistic Regression | 10 | 97.3684% |

## Confusion Matrix

    [[41, 1],
     [ 2, 70]]

Correct predictions: 111

Incorrect predictions: 3

Total testing samples: 114

![Confusion Matrix](./outputs/confusion_matrix.png)

## Classification Report

[Classification Report](./outputs/classification_report.txt)

## Singular Values

![Singular Values](./outputs/singular_values.png)

## Explained Variance

![Explained Variance](./outputs/explained_variance.png)

## Two-Dimensional Visualization

![SVD Visualization](./outputs/svd_2d_visualization.png)

## Reduced Dataset

Original training shape:

    (455, 30)

Reduced training shape:

    (455, 10)

[Reduced Training Dataset](./outputs/reduced_training_dataset.csv)

## Sample Prediction

Reference first test sample:

- Actual class: Malignant
- Predicted class: Malignant

The model's probability estimates
must not be interpreted as clinical
diagnostic certainty.

## Generated Reports

- [SVD Comparison](./outputs/svd_comparison.csv)
- [Cross-Validation Scores](./outputs/cross_validation_scores.csv)
- [Singular Values](./outputs/singular_values.csv)
- [Test Predictions](./outputs/test_predictions.csv)
- [Final Model Comparison](./outputs/final_model_comparison.csv)

## Observations

1. SVD reduces the number of features.

2. Classification accuracy depends on
   the number of retained components.

3. The configuration with 10 components
   achieved the highest mean CV accuracy
   in the reference experiment.

4. The baseline model achieved slightly
   higher independent testing accuracy.

5. SVD achieved substantial dimensionality
   reduction while retaining most of the
   classification performance.

6. Box-and-whisker plots help compare
   accuracy distributions across
   different configurations.

## Test Cases

### Test Case 1: Dataset Loading

Expected: 569 samples and 30 features.

### Test Case 2: Dataset Splitting

Expected: 455 training samples and
114 testing samples.

### Test Case 3: Standardization

Expected: StandardScaler is fitted
only on training data within each fold.

### Test Case 4: SVD Transformation

Expected: The transformed dataset
contains the selected number of components.

### Test Case 5: Cross-Validation

Expected: 15 accuracy scores for
each configuration.

### Test Case 6: Boxplot Generation

Expected: Accuracy distributions for
14 SVD configurations and one baseline.

### Test Case 7: Component Selection

Expected: Selection based on highest
mean cross-validation accuracy.

### Test Case 8: Classification

Expected: Predicted labels are
either malignant or benign.

### Test Case 9: Confusion Matrix

Expected: A 2 x 2 confusion matrix.

### Test Case 10: Output Generation

Expected: Graphs, CSV files and
classification reports are generated.

## Limitations

- SVD components may be difficult
  to interpret.
- Dimensionality reduction may remove
  useful predictive information.
- The results depend on the dataset,
  model and evaluation configuration.
- The model is not clinically validated.

## Result

Singular Value Decomposition is implemented
for dimensionality reduction and combined
with Logistic Regression for classification.

The reference experiment demonstrates
a reduction from 30 features to 10
components while retaining high
classification accuracy.

## Verification Status

The core classification workflow was
previously tested.

Complete script execution, plot generation
and local output verification are pending.
