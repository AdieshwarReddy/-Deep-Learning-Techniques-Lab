# Experiment 3: Backpropagation Algorithm - Output

## Execution Environment

- Programming Language: Python
- Libraries: NumPy, Pandas, Matplotlib
- Dataset: XOR
- Implementation: From scratch
- Execution Date: Record after execution

## Dataset

| Input 1 | Input 2 | Expected Output |
|---------|---------|-----------------|
| 0 | 0 | 0 |
| 0 | 1 | 1 |
| 1 | 0 | 1 |
| 1 | 1 | 0 |

## Neural Network Architecture

| Layer | Neurons | Activation |
|-------|---------|------------|
| Input | 2 | None |
| Hidden | 4 | Sigmoid |
| Output | 1 | Sigmoid |

## Trainable Parameters

| Parameter | Shape | Count |
|-----------|-------|-------|
| W1 | 2 x 4 | 8 |
| b1 | 1 x 4 | 4 |
| W2 | 4 x 1 | 4 |
| b2 | 1 x 1 | 1 |
| Total | | 17 |

## Training Configuration

| Parameter | Value |
|-----------|-------|
| Epochs | 10000 |
| Baseline learning rate | 0.5 |
| Loss | Binary Crossentropy |
| Optimizer | Batch Gradient Descent |
| Random seed | 42 |
| Classification threshold | 0.5 |

## Gradient Checking

- Numerical approximation: Central difference
- Epsilon: 0.00001
- Relative error threshold: 0.000001
- Measured relative error: Pending
- Gradient check status: Pending

[Gradient Checking Results](./outputs/gradient_check.txt)

## Learning Rate Comparison

| Learning Rate | Epochs | Final Loss | Training Accuracy |
|---------------|--------|------------|-------------------|
| 0.01 | 10000 | Pending | Pending |
| 0.1 | 10000 | Pending | Pending |
| 0.5 | 10000 | Pending | Pending |
| 1.0 | 10000 | Pending | Pending |
| 5.0 | 10000 | Pending | Pending |

## Training Loss

![Training Loss](./outputs/training_loss.png)

## Learning Rate Comparison

![Learning Rate Comparison](./outputs/learning_rate_comparison.png)

## Accuracy Comparison

![Accuracy Comparison](./outputs/accuracy_comparison.png)

## XOR Predictions

| Input 1 | Input 2 | Actual | Probability | Predicted |
|---------|---------|--------|-------------|-----------|
| 0 | 0 | 0 | Pending | Pending |
| 0 | 1 | 1 | Pending | Pending |
| 1 | 0 | 1 | Pending | Pending |
| 1 | 1 | 0 | Pending | Pending |

## Actual vs Predicted Output

![XOR Predictions](./outputs/xor_predictions.png)

## Decision Boundary

![Decision Boundary](./outputs/decision_boundary.png)

## Generated Results

- [Learning Rate Results](./outputs/learning_rate_results.csv)
- [XOR Predictions](./outputs/xor_predictions.csv)
- [Trained Parameters](./outputs/trained_parameters.npz)
- [Gradient Check](./outputs/gradient_check.txt)

## Expected Observations

- Backpropagation calculates gradients
  using the chain rule.

- Gradient descent updates the network
  parameters to reduce the loss.

- Smaller learning rates may require
  more epochs to converge.

- Larger learning rates may produce
  faster learning or unstable updates.

- A nonlinear hidden layer allows
  the network to represent XOR.

- Correctly classifying all four XOR
  samples produces 100 percent training
  accuracy.

These are theoretical expectations,
not measured experimental observations.

## Test Cases

### Test Case 1: Dataset Initialization

Expected: Four XOR input samples with
two features each.

### Test Case 2: Weight Initialization

Expected:

- W1 shape: (2, 4)
- b1 shape: (1, 4)
- W2 shape: (4, 1)
- b2 shape: (1, 1)

### Test Case 3: Forward Propagation

Expected: Four output probabilities
between zero and one.

### Test Case 4: Loss Calculation

Expected: A finite, nonnegative
Binary Crossentropy loss.

### Test Case 5: Backward Propagation

Expected: Each gradient has the same
shape as its corresponding parameter.

### Test Case 6: Gradient Checking

Expected: Relative gradient error
below 0.000001.

### Test Case 7: Parameter Updates

Expected: Weights and biases are
updated using gradient descent.

### Test Case 8: Learning Rate Comparison

Expected: Five learning rate
configurations are evaluated.

### Test Case 9: XOR Classification

Target: Predicted labels match
the XOR truth table.

### Test Case 10: Output Generation

Expected: Graphs, CSV files, trained
parameters and gradient checking
results are generated.

## Limitations

The dataset contains only four samples.

All samples are used for training and
evaluation because this experiment
demonstrates the learning of XOR.

The reported accuracy is training
accuracy, not independent test accuracy.

The decision boundary outside the
four XOR samples is not validated
against additional labeled data.

## Result

The program implements forward propagation,
error calculation, backward propagation
and gradient descent from scratch.

The effect of different learning rates
is analyzed using the XOR dataset.

## Verification Status

Pending actual execution.

Replace pending values with measured
results after executing the program.
