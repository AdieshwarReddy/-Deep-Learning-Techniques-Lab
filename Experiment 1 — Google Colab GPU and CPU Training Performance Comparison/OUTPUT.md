# Experiment 1: CPU vs GPU Comparison - Output

## Execution Environment

- Platform: Google Colab
- Programming Language: Python
- Framework: TensorFlow and Keras
- Dataset: MNIST
- CPU Model: Record after execution
- GPU Model: Record after execution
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
| Normalized pixel range | 0 to 1 |

## Sample Images

![MNIST Samples](./outputs/mnist_samples.png)

## Neural Network Architecture

| Layer | Output Size | Parameters |
|-------|-------------|------------|
| Flatten | 784 | 0 |
| Dense | 512 | 401920 |
| Dense | 256 | 131328 |
| Dense | 10 | 2570 |
| Total | | 535818 |

## Training Configuration

| Parameter | Value |
|-----------|-------|
| Epochs | 5 |
| Batch size | 128 |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Loss | Sparse Categorical Crossentropy |
| Random seed | 42 |

## Experimental Results

| Metric | CPU | GPU |
|--------|-----|-----|
| Training time | Pending | Pending |
| Training accuracy | Pending | Pending |
| Validation accuracy | Pending | Pending |
| Test accuracy | Pending | Pending |
| Test loss | Pending | Pending |

## Training Time Comparison

![Training Time](./outputs/training_time_comparison.png)

## Accuracy Comparison

![Accuracy Comparison](./outputs/accuracy_comparison.png)

## Loss Comparison

![Loss Comparison](./outputs/loss_comparison.png)

## Performance Results

[Performance Comparison CSV](./outputs/performance_comparison.csv)

## Speedup Calculation

    Speedup = CPU training time / GPU training time

Actual speedup: Pending execution.

## Training Time Reduction

    Reduction (%) =
        ((CPU time - GPU time) / CPU time) * 100

Actual reduction: Pending execution.

## Illustrative Example

The following values demonstrate the
calculation and are not measured results.

CPU training time: 120 seconds

GPU training time: 30 seconds

    Speedup = 120 / 30

    Speedup = 4x

    Time reduction = ((120 - 30) / 120) * 100

    Time reduction = 75%

## Test Cases

### Test Case 1: Dataset Loading

Expected:

60,000 official training images and
10,000 official testing images.

### Test Case 2: Normalization

Expected:

All normalized pixel values range
between zero and one.

### Test Case 3: Dataset Splitting

Expected:

- Training: 50,000
- Validation: 10,000
- Testing: 10,000

### Test Case 4: Model Architecture

Expected:

535,818 trainable parameters.

### Test Case 5: GPU Detection

Expected:

Available GPU devices are displayed.

If no GPU is available, the GPU training
experiment is skipped.

### Test Case 6: Fair Comparison

Expected:

CPU and GPU models use identical
initial weights and training settings.

### Test Case 7: Classification Output

Expected:

Ten class probabilities are generated
for each input image.

### Test Case 8: Performance Measurement

Expected:

Training times and model evaluation
metrics are recorded.

### Test Case 9: Output Files

Expected:

Graphs and CSV files are generated
inside the outputs directory.

## Observations

- CPUs support general-purpose computation.
- GPUs support highly parallel computation.
- Neural networks require matrix operations.
- GPU acceleration can reduce training time.
- Actual speedup depends on hardware and workload.
- CPU and GPU accuracy may differ slightly
  because of numerical computation differences.

## Result

The program implements a controlled CPU and
GPU training comparison using the MNIST dataset.

Actual performance results must be recorded
after executing the program.

## Verification Status

Pending actual execution.

Replace pending values with measured results
and upload the generated output files.
