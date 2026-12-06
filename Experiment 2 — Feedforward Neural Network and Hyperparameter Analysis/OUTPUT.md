# Experiment 2: Feedforward Neural Network - Output

## Execution Environment

- Platform: Google Colab
- Language: Python
- Framework: TensorFlow and Keras
- Dataset: Fashion-MNIST
- Hardware: Record after execution
- Execution Date: Record after execution

## Dataset Information

| Property | Value |
|----------|-------|
| Total images | 70,000 |
| Training images | 50,000 |
| Validation images | 10,000 |
| Testing images | 10,000 |
| Image dimensions | 28 x 28 |
| Number of classes | 10 |

## Sample Images

![Fashion-MNIST Samples](./outputs/fashion_mnist_samples.png)

## Baseline Architecture

| Layer | Output Size | Parameters |
|-------|-------------|------------|
| Flatten | 784 | 0 |
| Dense | 128 | 100480 |
| Dense | 64 | 8256 |
| Dense | 10 | 650 |
| Total | | 109386 |

## Hyperparameter Comparison

| Configuration | Training Accuracy | Validation Accuracy | Validation Loss | Training Time |
|---------------|-------------------|---------------------|-----------------|---------------|
| Baseline | Pending | Pending | Pending | Pending |
| Low Learning Rate | Pending | Pending | Pending | Pending |
| High Learning Rate | Pending | Pending | Pending | Pending |
| Small Batch | Pending | Pending | Pending | Pending |
| Large Batch | Pending | Pending | Pending | Pending |
| Tanh Activation | Pending | Pending | Pending | Pending |
| Sigmoid Activation | Pending | Pending | Pending | Pending |
| SGD Optimizer | Pending | Pending | Pending | Pending |
| RMSprop Optimizer | Pending | Pending | Pending | Pending |
| Wider Network | Pending | Pending | Pending | Pending |
| Dropout | Pending | Pending | Pending | Pending |
| More Epochs | Pending | Pending | Pending | Pending |

## Accuracy Comparison

![Accuracy Comparison](./outputs/accuracy_comparison.png)

## Loss Comparison

![Loss Comparison](./outputs/loss_comparison.png)

## Training Time Comparison

![Training Time Comparison](./outputs/training_time_comparison.png)

## Best Model Configuration

- Selected configuration: Pending
- Validation accuracy: Pending
- Test accuracy: Pending
- Test loss: Pending

## Best Model Learning Curves

![Learning Curves](./outputs/best_model_learning_curves.png)

## Confusion Matrix

![Confusion Matrix](./outputs/confusion_matrix.png)

## Sample Predictions

![Sample Predictions](./outputs/sample_predictions.png)

Green labels represent correct predictions.

Red labels represent incorrect predictions.

## Classification Report

[View Classification Report](./outputs/classification_report.txt)

## Experimental Data

- [Hyperparameter Results](./outputs/hyperparameter_results.csv)
- [Training Histories](./outputs/training_histories.json)
- [Best Model Results](./outputs/best_model_results.json)

## Expected Observations

### Learning Rate

A low learning rate may result in slow
convergence.

An excessively high learning rate may
cause unstable optimization.

### Batch Size

Smaller batches provide more frequent
parameter updates.

Larger batches provide fewer updates per
epoch and may improve hardware utilization.

### Activation Functions

ReLU often provides effective optimization
for hidden layers.

Sigmoid and Tanh may experience saturation
and vanishing gradients.

### Optimizers

Adam, SGD and RMSprop use different
parameter update strategies.

Their relative performance depends on
the dataset and training configuration.

### Network Width

Increasing the number of hidden neurons
increases model capacity and parameter count.

### Dropout

Dropout may reduce overfitting by
regularizing the neural network.

### Epochs

Additional epochs may improve learning,
but excessive training can cause overfitting.

These observations are theoretical
expectations, not measured findings.

## Test Cases

### Test Case 1: Dataset Loading

Expected: Fashion-MNIST loads successfully.

### Test Case 2: Normalization

Expected: Pixel values range from 0 to 1.

### Test Case 3: Dataset Splitting

Expected:

- Training: 50,000 images
- Validation: 10,000 images
- Testing: 10,000 images

### Test Case 4: Baseline Architecture

Expected: 109,386 trainable parameters.

### Test Case 5: Hyperparameter Configurations

Expected: 12 configurations are trained.

### Test Case 6: Output Predictions

Expected: Ten class probabilities are
generated for each test image.

### Test Case 7: Model Selection

Expected: The configuration with the
highest final validation accuracy is selected.

### Test Case 8: Confusion Matrix

Expected: A 10 x 10 confusion matrix.

### Test Case 9: Classification Report

Expected: Precision, recall, F1-score and
support for all ten classes.

### Test Case 10: Output Generation

Expected: Graphs, CSV, JSON and classification
report files are generated.

## Result

The program implements a feedforward neural
network and compares different hyperparameter
configurations using Fashion-MNIST.

The selected model is evaluated using
the independent test dataset.

## Verification Status

Pending actual execution.

Replace pending values with measured
results after executing the program.
