# Experiment 4: Gradient Descent Algorithms - Output

## Execution Environment

- Programming Language: Python
- Libraries: NumPy, Pandas, Matplotlib, Scikit-learn
- Model: Logistic Regression
- Dataset: Synthetic Life Insurance Dataset
- Execution Date: Record after execution

## Dataset Information

| Property | Value |
|----------|-------|
| Total samples | 40 |
| Training samples | 32 |
| Testing samples | 8 |
| Input features | 1 |
| Target classes | 2 |
| Input feature | Age |
| Target | Insurance purchase |

## Dataset Visualization

![Insurance Dataset](./outputs/insurance_dataset.png)

## Training Configuration

| Parameter | Value |
|-----------|-------|
| Learning rate | 0.05 |
| Epochs | 500 |
| Mini-batch size | 8 |
| Initial weight | 0 |
| Initial bias | 0 |
| Random seed | 42 |
| Classification threshold | 0.5 |

## Initial Loss

With zero initial weight and bias:

    Predicted probability = 0.5

    Initial Binary Crossentropy = -log(0.5)

    Initial loss = 0.693147

## Parameter Update Comparison

| Algorithm | Updates per Epoch | Total Updates |
|-----------|-------------------|---------------|
| Batch GD | 1 | 500 |
| Stochastic GD | 32 | 16000 |
| Mini-Batch GD | 4 | 2000 |

These values are calculated from the
training configuration.

## Performance Comparison

| Algorithm | Training Accuracy | Testing Accuracy | Final Loss | Training Time |
|-----------|-------------------|------------------|------------|---------------|
| Batch GD | Pending | Pending | Pending | Pending |
| Stochastic GD | Pending | Pending | Pending | Pending |
| Mini-Batch GD | Pending | Pending | Pending | Pending |

## Batch Gradient Descent

![Batch GD Loss](./outputs/batch_gradient_descent_loss.png)

[Classification Report](./outputs/batch_gradient_descent_report.txt)

## Stochastic Gradient Descent

![Stochastic GD Loss](./outputs/stochastic_gradient_descent_loss.png)

[Classification Report](./outputs/stochastic_gradient_descent_report.txt)

## Mini-Batch Gradient Descent

![Mini-Batch GD Loss](./outputs/mini_batch_gradient_descent_loss.png)

[Classification Report](./outputs/mini_batch_gradient_descent_report.txt)

## Loss Comparison

![Loss Comparison](./outputs/loss_comparison.png)

## Accuracy Comparison

![Accuracy Comparison](./outputs/accuracy_comparison.png)

## Parameter Updates

![Update Comparison](./outputs/updates_comparison.png)

## Training Time Comparison

![Training Time Comparison](./outputs/training_time_comparison.png)

## Prediction Curves

![Prediction Curves](./outputs/prediction_curves.png)

## Sample Predictions

| Age | Batch GD | Stochastic GD | Mini-Batch GD |
|-----|----------|---------------|---------------|
| 20 | Pending | Pending | Pending |
| 25 | Pending | Pending | Pending |
| 30 | Pending | Pending | Pending |
| 35 | Pending | Pending | Pending |
| 40 | Pending | Pending | Pending |
| 45 | Pending | Pending | Pending |
| 50 | Pending | Pending | Pending |
| 60 | Pending | Pending | Pending |

## Generated Reports

- [Performance Comparison](./outputs/gradient_descent_comparison.csv)
- [Sample Predictions](./outputs/sample_predictions.csv)
- [Batch GD Results](./outputs/batch_gradient_descent_results.json)
- [Stochastic GD Results](./outputs/stochastic_gradient_descent_results.json)
- [Mini-Batch GD Results](./outputs/mini_batch_gradient_descent_results.json)

## Expected Observations

### Batch Gradient Descent

Uses the entire training dataset to
calculate each gradient update.

It may produce a smoother loss curve.

### Stochastic Gradient Descent

Updates parameters after processing
each individual training sample.

Its gradient estimates are noisier.

### Mini-Batch Gradient Descent

Uses small groups of training samples
to calculate gradient updates.

It balances update frequency and
computational efficiency.

These observations describe theoretical
properties rather than measured findings.

## Test Cases

### Test Case 1: Dataset Loading

Expected: 40 samples are loaded.

### Test Case 2: Dataset Splitting

Expected: 32 training samples and
8 testing samples.

### Test Case 3: Standardization

Expected: Training features have
approximately zero mean and unit variance.

### Test Case 4: Initial Parameters

Expected: Weight and bias equal zero.

### Test Case 5: Initial Loss

Expected: Approximately 0.693147.

### Test Case 6: Batch Gradient Descent

Expected: 500 parameter updates.

### Test Case 7: Stochastic Gradient Descent

Expected: 16000 parameter updates.

### Test Case 8: Mini-Batch Gradient Descent

Expected: 2000 parameter updates.

### Test Case 9: Prediction Probabilities

Expected: Probabilities between zero and one.

### Test Case 10: Classification

Expected: Predicted labels are either
zero or one.

### Test Case 11: Confusion Matrix

Expected: A 2 x 2 confusion matrix.

### Test Case 12: Output Generation

Expected: Graphs, CSV files, JSON files
and classification reports are generated.

## Limitations

- The dataset contains synthetic records.
- Only one input feature is used.
- The testing dataset is very small.
- Equal epochs produce unequal update counts.
- Execution times depend on hardware.
- Results are not intended for commercial
  insurance decisions.

## Result

The three gradient descent algorithms
are implemented using logistic regression.

Their optimization behavior, classification
performance and parameter update counts
are compared.

## Verification Status

Pending actual execution.

Replace pending values with measured
results after running the programs.
