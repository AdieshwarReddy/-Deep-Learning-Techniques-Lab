# Experiment 1: Google Colab GPU and CPU Comparison

## Aim

To become familiar with Google Colab and GPU
processing, perform basic dataset preprocessing,
train a neural network and compare its training
performance using CPU and GPU.

## Software Requirements

- Python
- Google Colab
- TensorFlow
- Keras
- NumPy
- Pandas
- Matplotlib

## Theory

### Google Colab

Google Colaboratory is a cloud-based notebook
environment that allows users to write and
execute Python programs.

It provides access to computing resources
including CPUs, GPUs and TPUs, subject to
availability and usage limits.

### CPU

CPU stands for Central Processing Unit.

A CPU is a general-purpose processor designed
to execute a wide variety of instructions.

CPUs typically contain relatively few powerful
processing cores and are suitable for sequential
and general-purpose computation.

### GPU

GPU stands for Graphics Processing Unit.

A GPU contains many processing units designed
to perform parallel numerical computations.

GPUs are widely used in deep learning because
neural networks require large numbers of matrix
multiplications and tensor operations.

### CPU vs GPU

| Feature | CPU | GPU |
|---------|-----|-----|
| Full form | Central Processing Unit | Graphics Processing Unit |
| Architecture | General-purpose cores | Highly parallel processing units |
| Sequential processing | Strong | Workload dependent |
| Parallel processing | Supported | Highly optimized |
| Deep learning training | Supported | Often faster |
| Applications | General computing | Graphics and parallel computation |

GPU acceleration does not guarantee faster
execution for every workload.

Performance depends on model size, hardware,
batch size and data transfer overhead.

## MNIST Dataset

MNIST is a dataset containing grayscale images
of handwritten digits from zero to nine.

| Property | Value |
|----------|-------|
| Total images | 70,000 |
| Official training images | 60,000 |
| Official testing images | 10,000 |
| Image dimensions | 28 x 28 |
| Channels | 1 |
| Classes | 10 |
| Pixel range | 0 to 255 |

## Data Preprocessing

1. Load the MNIST dataset.
2. Convert pixel values to float32.
3. Normalize pixel values by dividing by 255.
4. Split training data into training and
   validation subsets.
5. Preserve the official test dataset for
   final evaluation.

### Normalization

    Normalized pixel = Original pixel / 255

After normalization, pixel values range
between zero and one.

## Dataset Splitting

| Dataset | Number of Images |
|---------|------------------|
| Training | 50,000 |
| Validation | 10,000 |
| Testing | 10,000 |

## Artificial Neural Network

An Artificial Neural Network is a computational
model consisting of interconnected neurons.

Each neuron calculates a weighted sum of inputs
and applies an activation function.

    z = sum(w * x) + b

    a = activation(z)

Where:

- x represents input values.
- w represents weights.
- b represents bias.
- a represents neuron output.

## Model Architecture

| Layer | Configuration |
|-------|---------------|
| Input | 28 x 28 |
| Flatten | 784 values |
| Dense | 512 neurons, ReLU |
| Dense | 256 neurons, ReLU |
| Output | 10 neurons, Softmax |

## Activation Functions

### ReLU

Rectified Linear Unit:

    ReLU(x) = max(0, x)

ReLU introduces nonlinearity into the network.

### Softmax

Softmax converts output logits into a
probability distribution across classes.

The output contains ten probabilities,
one for each digit class.

## Loss Function

Sparse Categorical Crossentropy is used for
multiclass classification with integer labels.

## Optimizer

Adam optimizer is used to update the weights
and biases of the neural network.

## Training Configuration

| Parameter | Value |
|-----------|-------|
| Epochs | 5 |
| Batch size | 128 |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Loss function | Sparse Categorical Crossentropy |
| Random seed | 42 |

## Fair Performance Comparison

Both CPU and GPU models use:

- Identical architecture.
- Identical initial weights.
- Identical training dataset.
- Identical validation dataset.
- Identical batch size.
- Identical number of epochs.
- Identical optimizer configuration.
- Identical sample order.

Training time includes the model.fit operation,
validation and initial tracing overhead.

Model construction and final test evaluation
are excluded from the measured training time.

## Speedup Calculation

    Speedup = CPU training time / GPU training time

For example:

    CPU training time = 120 seconds
    GPU training time = 30 seconds

    Speedup = 120 / 30 = 4

This is an illustrative calculation, not an
actual experimental measurement.

## Time Reduction

    Time reduction (%) =
        ((CPU time - GPU time) / CPU time) * 100

## Algorithm

1. Import required libraries.
2. Set the random seed.
3. Detect available GPU devices.
4. Load the MNIST dataset.
5. Normalize the images.
6. Split training and validation data.
7. Define the neural network architecture.
8. Generate initial model weights.
9. Create the CPU model.
10. Restore the initial weights.
11. Train the CPU model.
12. Measure CPU training time.
13. Evaluate CPU model performance.
14. Check GPU availability.
15. Create the GPU model if available.
16. Restore identical initial weights.
17. Train the GPU model.
18. Measure GPU training time.
19. Evaluate GPU model performance.
20. Compare training times and accuracy.
21. Calculate GPU speedup.
22. Generate comparison graphs.
23. Save experimental results.

## Complexity Analysis

For a fully connected neural network with
layer sizes n0, n1, ..., nL:

Forward propagation complexity per sample:

    O(sum(n_previous * n_current))

For N training samples and E epochs:

    O(E * N * sum(n_previous * n_current))

Backpropagation has a comparable asymptotic
computational cost.

GPU acceleration changes practical execution
time through parallelism but does not change
the algorithm's asymptotic complexity.

## Applications

- Image classification
- Computer vision
- Natural language processing
- Scientific computing
- Large-scale neural network training
- Artificial intelligence research

## Result

A feedforward neural network is implemented
using TensorFlow and Keras.

The MNIST dataset is preprocessed and used
to compare CPU and GPU training performance.

Actual training times, accuracy and speedup
must be recorded after execution.
