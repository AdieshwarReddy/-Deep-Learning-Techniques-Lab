# Experiment 10: AlexNet and GoogLeNet - Output

## Execution Environment

- Programming Language: Python
- Framework: TensorFlow and Keras
- Dataset: CIFAR-10
- Models: AlexNet and GoogLeNet
- Execution Date: Record after execution
- Hardware: Record after execution

## Dataset Information

| Property | Value |
|----------|-------|
| Total images | 60000 |
| Training images | 45000 |
| Validation images | 5000 |
| Testing images | 10000 |
| Image dimensions | 32 x 32 x 3 |
| Model resize dimensions | 64 x 64 x 3 |
| Number of classes | 10 |
| Pixel normalization | 0 to 1 |

## Sample Dataset Images

![CIFAR-10 Samples](./outputs/cifar10_samples.png)

## Training Configuration

| Parameter | Value |
|-----------|-------|
| Optimizer | Adam |
| Learning rate | 0.001 |
| Maximum epochs | 20 |
| Batch size | 64 |
| Early stopping patience | 5 |
| Random seed | 42 |
| Loss | Sparse Categorical Crossentropy |

# Part A: AlexNet

## Architecture

| Layer | Output Shape |
|-------|--------------|
| Input | 32 x 32 x 3 |
| Resize | 64 x 64 x 3 |
| Conv1 | 32 x 32 x 64 |
| MaxPooling | 16 x 16 x 64 |
| Conv2 | 16 x 16 x 192 |
| MaxPooling | 8 x 8 x 192 |
| Conv3 | 8 x 8 x 384 |
| Conv4 | 8 x 8 x 256 |
| Conv5 | 8 x 8 x 256 |
| MaxPooling | 4 x 4 x 256 |
| Flatten | 4096 |
| Dense1 | 512 |
| Dense2 | 256 |
| Output | 10 |

[AlexNet Model Summary](./outputs/alexnet/model_summary.txt)

## AlexNet Training Results

| Metric | Value |
|--------|-------|
| Parameters | Pending |
| Epochs completed | Pending |
| Training time | Pending |
| Test accuracy | Pending |
| Test loss | Pending |
| Macro precision | Pending |
| Macro recall | Pending |
| Macro F1 score | Pending |

## AlexNet Learning Curves

![AlexNet Learning Curves](./outputs/alexnet/learning_curves.png)

## AlexNet Confusion Matrix

![AlexNet Confusion Matrix](./outputs/alexnet/confusion_matrix.png)

## AlexNet Sample Predictions

![AlexNet Predictions](./outputs/alexnet/sample_predictions.png)

## AlexNet Reports

- [Training History](./outputs/alexnet/training_history.csv)
- [Classification Report](./outputs/alexnet/classification_report.txt)
- [Confusion Matrix CSV](./outputs/alexnet/confusion_matrix.csv)
- [Test Predictions](./outputs/alexnet/test_predictions.csv)
- [Evaluation Results](./outputs/alexnet/results.json)

# Part B: GoogLeNet

## Architecture

| Stage | Output Channels |
|-------|-----------------|
| Initial convolution | 64 |
| Stem convolution | 192 |
| Inception 3a | 256 |
| Inception 3b | 480 |
| Inception 4a | 512 |
| Inception 4b | 512 |
| Inception 4c | 512 |
| Inception 4d | 528 |
| Inception 4e | 832 |
| Inception 5a | 832 |
| Inception 5b | 1024 |
| Global Average Pooling | 1024 |
| Classification Output | 10 |

[GoogLeNet Model Summary](./outputs/googlenet/model_summary.txt)

## GoogLeNet Training Results

| Metric | Value |
|--------|-------|
| Parameters | Pending |
| Epochs completed | Pending |
| Training time | Pending |
| Test accuracy | Pending |
| Test loss | Pending |
| Macro precision | Pending |
| Macro recall | Pending |
| Macro F1 score | Pending |

## GoogLeNet Learning Curves

![GoogLeNet Learning Curves](./outputs/googlenet/learning_curves.png)

## GoogLeNet Confusion Matrix

![GoogLeNet Confusion Matrix](./outputs/googlenet/confusion_matrix.png)

## GoogLeNet Sample Predictions

![GoogLeNet Predictions](./outputs/googlenet/sample_predictions.png)

## GoogLeNet Reports

- [Training History](./outputs/googlenet/training_history.csv)
- [Classification Report](./outputs/googlenet/classification_report.txt)
- [Confusion Matrix CSV](./outputs/googlenet/confusion_matrix.csv)
- [Test Predictions](./outputs/googlenet/test_predictions.csv)
- [Evaluation Results](./outputs/googlenet/results.json)

# Part C: Model Comparison

## Performance Comparison

| Metric | AlexNet | GoogLeNet |
|--------|---------|-----------|
| Parameters | Pending | Pending |
| Test accuracy | Pending | Pending |
| Test loss | Pending | Pending |
| Macro precision | Pending | Pending |
| Macro recall | Pending | Pending |
| Macro F1 score | Pending | Pending |
| Training time | Pending | Pending |
| Epochs completed | Pending | Pending |

[Model Comparison Report](./outputs/model_comparison.csv)

## Accuracy Comparison

![Accuracy Comparison](./outputs/accuracy_comparison.png)

## Loss Comparison

![Loss Comparison](./outputs/loss_comparison.png)

## Parameter Comparison

![Parameter Comparison](./outputs/parameter_comparison.png)

## Training Time Comparison

![Training Time Comparison](./outputs/training_time_comparison.png)

## F1 Score Comparison

![F1 Comparison](./outputs/f1_comparison.png)

## Validation Accuracy Comparison

![Validation Accuracy](./outputs/validation_accuracy_comparison.png)

## Mathematical Example

Consider a classification model
that correctly predicts 8500
out of 10000 testing images.

    Accuracy = 8500 / 10000

    Accuracy = 0.85

    Accuracy Percentage = 85%

This is an illustrative example,
not a measured result of either model.

## Expected Observations

1. AlexNet extracts image features
   through sequential convolution layers.

2. GoogLeNet extracts multi-scale
   features using parallel branches.

3. Both architectures generate
   ten-class probability distributions.

4. Dropout helps reduce overfitting.

5. Data augmentation improves
   training image diversity.

6. Global average pooling reduces
   the need for large dense layers.

7. Classification performance can
   differ across object categories.

8. Model parameter counts and
   training times may differ.

9. Higher architectural complexity
   does not guarantee better accuracy.

## Test Cases

### Test Case 1: Dataset Loading

Expected: CIFAR-10 loads successfully.

### Test Case 2: Image Normalization

Expected: Pixel values range from
zero to one.

### Test Case 3: Dataset Splitting

Expected: 45000 training images,
5000 validation images and
10000 testing images.

### Test Case 4: AlexNet Construction

Expected: Five convolutional layers
and three fully connected layers
are constructed.

### Test Case 5: Inception Module

Expected: Four parallel branches
produce feature maps with compatible
spatial dimensions.

### Test Case 6: Feature Concatenation

Expected: Inception branch outputs
are concatenated along the channel axis.

### Test Case 7: GoogLeNet Construction

Expected: Nine Inception modules
are constructed.

### Test Case 8: Output Layer

Expected: Both models generate
ten class probabilities.

### Test Case 9: Model Training

Expected: Training and validation
metrics are recorded.

### Test Case 10: Classification

Expected: Both models predict
CIFAR-10 class labels.

### Test Case 11: Confusion Matrix

Expected: A 10 x 10 confusion matrix
is generated for each model.

### Test Case 12: Model Comparison

Expected: Accuracy, loss, parameter
count, F1 score and training time
are compared.

### Test Case 13: Model Saving

Expected: Both trained models
are saved in Keras format.

## Saved Models

    outputs/alexnet/alexnet.keras

    outputs/googlenet/googlenet.keras

Large model files should not be
committed directly to GitHub.

## Limitations

- Both architectures are modified
  for CIFAR-10.

- Original ImageNet architectures
  are not reproduced exactly.

- GoogLeNet auxiliary classifiers
  are omitted.

- Both models are trained from scratch.

- Training time depends on hardware.

- Early stopping may produce different
  completed epoch counts.

- A single random seed does not
  establish statistical superiority.

- Parameter count does not directly
  determine computational efficiency.

- No inference latency or memory
  benchmark is performed.

## Result

Modified AlexNet and GoogLeNet
architectures are implemented
for CIFAR-10 image classification.

Both architectures are evaluated
using classification metrics
and model comparison reports.

## Verification Status

Actual training and evaluation
are pending execution.

Replace pending values with measured
results after executing both programs.
