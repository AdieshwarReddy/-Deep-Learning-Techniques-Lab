# Experiment 3: Backpropagation Algorithm

## Aim

To study and implement the backpropagation
algorithm using Python, calculate prediction
errors and analyze the effect of different
learning rates on neural network training.

## Software Requirements

- Python
- NumPy
- Pandas
- Matplotlib
- Google Colab or Jupyter Notebook
- Visual Studio Code (optional)

## Theory

### Backpropagation

Backpropagation stands for backward
propagation of errors.

It is an algorithm used to calculate
gradients of a neural network's loss
function with respect to its trainable
weights and biases.

Backpropagation uses the chain rule of
calculus to propagate gradients from
the output layer toward earlier layers.

An optimizer uses these gradients to
update the network parameters.

## Training Process

Neural network training consists of:

1. Weight and bias initialization.
2. Forward propagation.
3. Loss calculation.
4. Backward propagation.
5. Parameter updates.
6. Repetition until training is completed.

## XOR Dataset

The XOR (Exclusive OR) problem is a
nonlinear binary classification problem.

| Input 1 | Input 2 | Output |
|---------|---------|--------|
| 0 | 0 | 0 |
| 0 | 1 | 1 |
| 1 | 0 | 1 |
| 1 | 1 | 0 |

The XOR problem cannot be solved perfectly
using a single linear decision boundary.

A neural network with a nonlinear hidden
layer can learn the XOR relationship.

## Neural Network Architecture

| Layer | Number of Neurons |
|-------|-------------------|
| Input layer | 2 |
| Hidden layer | 4 |
| Output layer | 1 |

Activation function: Sigmoid

## Trainable Parameters

Input-to-hidden weights:

    2 x 4 = 8

Hidden layer biases:

    4

Hidden-to-output weights:

    4 x 1 = 4

Output layer bias:

    1

Total trainable parameters:

    8 + 4 + 4 + 1 = 17

## Sigmoid Activation Function

    sigmoid(z) = 1 / (1 + exp(-z))

The sigmoid function maps finite real
numbers to values between zero and one.

### Sigmoid Derivative

    sigmoid'(z) = sigmoid(z) *
                  (1 - sigmoid(z))

## Forward Propagation

Hidden layer:

    Z1 = XW1 + b1

    A1 = sigmoid(Z1)

Output layer:

    Z2 = A1W2 + b2

    A2 = sigmoid(Z2)

Where:

- X represents input features.
- W1 represents hidden layer weights.
- b1 represents hidden layer biases.
- A1 represents hidden layer activations.
- W2 represents output layer weights.
- b2 represents output layer bias.
- A2 represents predicted probabilities.

## Error Calculation

Binary Crossentropy is used as the
loss function.

    L = -(1/m) * sum(
        Y * log(A2) +
        (1 - Y) * log(1 - A2)
    )

Where:

- m is the number of training samples.
- Y represents actual labels.
- A2 represents predicted probabilities.

For numerical stability, the program
calculates the equivalent loss directly
from the output logits using logaddexp.

## Backward Propagation

### Output Layer Gradient

For sigmoid activation combined with
Binary Crossentropy:

    dZ2 = A2 - Y

### Output Layer Weight Gradient

    dW2 = (A1.T @ dZ2) / m

### Output Layer Bias Gradient

    db2 = sum(dZ2) / m

### Hidden Layer Gradient

    dZ1 = (dZ2 @ W2.T) *
          A1 * (1 - A1)

### Hidden Layer Weight Gradient

    dW1 = (X.T @ dZ1) / m

### Hidden Layer Bias Gradient

    db1 = sum(dZ1) / m

## Gradient Descent

Gradient descent updates trainable
parameters in the opposite direction
of their loss gradients.

    W = W - learning_rate * dW

    b = b - learning_rate * db

All gradients are calculated before
updating any parameter.

## Learning Rate

The learning rate controls the magnitude
of parameter updates.

A small learning rate may cause slow
convergence.

A large learning rate may cause unstable
training or oscillation.

## Learning Rate Configurations

| Configuration | Learning Rate |
|---------------|---------------|
| Very Low | 0.01 |
| Low | 0.1 |
| Baseline | 0.5 |
| High | 1.0 |
| Very High | 5.0 |

All configurations use identical initial
parameters and training data.

## Training Configuration

| Parameter | Value |
|-----------|-------|
| Input neurons | 2 |
| Hidden neurons | 4 |
| Output neurons | 1 |
| Activation | Sigmoid |
| Loss | Binary Crossentropy |
| Optimizer | Batch Gradient Descent |
| Epochs | 10000 |
| Baseline learning rate | 0.5 |
| Random seed | 42 |

## Gradient Checking

Gradient checking compares analytical
gradients calculated using backpropagation
with numerical gradient approximations.

Central difference approximation:

    gradient = (
        L(theta + epsilon) -
        L(theta - epsilon)
    ) / (2 * epsilon)

A small relative difference indicates
that the analytical gradient implementation
is consistent with the numerical approximation.

Gradient checking is performed at the
initial parameter values.

## Algorithm

1. Import required Python libraries.
2. Define the XOR dataset.
3. Initialize weights and biases.
4. Define the sigmoid activation function.
5. Perform forward propagation.
6. Calculate Binary Crossentropy loss.
7. Calculate output layer gradients.
8. Calculate hidden layer gradients.
9. Perform numerical gradient checking.
10. Update weights and biases.
11. Repeat training for the specified epochs.
12. Generate binary predictions.
13. Calculate classification accuracy.
14. Repeat for different learning rates.
15. Compare training loss and accuracy.
16. Visualize the decision boundary.
17. Save experimental results.

## Complexity Analysis

Let:

- N = number of training samples
- D = number of input features
- H = number of hidden neurons
- O = number of output neurons
- E = number of epochs

Forward propagation complexity:

    O(N * (D * H + H * O))

Backward propagation complexity:

    O(N * (D * H + H * O))

Total training complexity:

    O(E * N * (D * H + H * O))

Parameter storage complexity:

    O(D * H + H * O + H + O)

Additional memory is required for
activations, gradients and training data.

## Advantages

- Enables multilayer neural network training.
- Efficiently calculates parameter gradients.
- Supports nonlinear function approximation.
- Can be combined with different optimizers.
- Applicable to many neural architectures.

## Limitations

- Sensitive to learning rate selection.
- May experience vanishing gradients.
- May experience exploding gradients.
- Does not guarantee a global minimum.
- Training performance depends on initialization.

## Applications

- Image recognition
- Speech recognition
- Pattern classification
- Natural language processing
- Medical image analysis
- Time-series forecasting
- Artificial intelligence systems

## Result

The backpropagation algorithm is implemented
from scratch using NumPy.

The neural network is trained on the XOR
dataset using different learning rates.

Training loss, classification accuracy,
gradient checking results and decision
boundaries are analyzed.

Actual experimental results must be
recorded after executing the program.
