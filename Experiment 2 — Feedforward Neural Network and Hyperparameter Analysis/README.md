# Experiment 2: Feedforward Neural Network and Hyperparameter Analysis

## Aim

To study and implement a feedforward neural
network and analyze the impact of different
hyperparameters on classification performance.

## Software Requirements

- Python
- TensorFlow
- Keras
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Google Colab or Jupyter Notebook

## Theory

### Feedforward Neural Network

A Feedforward Neural Network (FNN) is an
artificial neural network in which information
flows from the input layer through hidden
layers to the output layer.

There are no recurrent connections or
feedback loops in the network architecture.

## Architecture

Input Layer
    |
    v
Flatten Layer (784 features)
    |
    v
Hidden Layer 1 (128 neurons, ReLU)
    |
    v
Hidden Layer 2 (64 neurons, ReLU)
    |
    v
Output Layer (10 neurons, Softmax)

## Components of a Neural Network

### Input Layer

Receives input features from the dataset.

### Hidden Layers

Perform mathematical transformations and
learn useful representations from input data.

### Output Layer

Produces the final classification probabilities.

### Weights

Trainable parameters that determine the
contribution of individual input features.

### Bias

A trainable parameter that shifts the weighted
sum before applying an activation function.

### Forward Propagation

The process of passing input data through
the network to generate predictions.

    z = Wx + b

    a = activation(z)

### Backpropagation

The process of computing gradients of the
loss function with respect to network
parameters using the chain rule.

### Optimization

The process of updating network parameters
to minimize the loss function.

## Dataset: Fashion-MNIST

Fashion-MNIST contains grayscale images
of clothing and fashion products.

| Property | Value |
|----------|-------|
| Total images | 70,000 |
| Official training images | 60,000 |
| Official testing images | 10,000 |
| Image dimensions | 28 x 28 |
| Number of classes | 10 |
| Channels | 1 |

## Class Labels

| Label | Class |
|-------|-------|
| 0 | T-shirt/top |
| 1 | Trouser |
| 2 | Pullover |
| 3 | Dress |
| 4 | Coat |
| 5 | Sandal |
| 6 | Shirt |
| 7 | Sneaker |
| 8 | Bag |
| 9 | Ankle boot |

## Data Preprocessing

1. Load the Fashion-MNIST dataset.
2. Convert image values to float32.
3. Normalize pixel values by dividing by 255.
4. Split training data using stratified sampling.
5. Preserve the independent test dataset.

## Dataset Splitting

| Dataset | Number of Images |
|---------|------------------|
| Training | 50,000 |
| Validation | 10,000 |
| Testing | 10,000 |

## Activation Functions

### ReLU

Rectified Linear Unit:

    ReLU(x) = max(0, x)

ReLU introduces nonlinearity and is commonly
used in hidden layers.

### Sigmoid

    sigmoid(x) = 1 / (1 + exp(-x))

Produces values between zero and one.

### Tanh

    tanh(x) = (exp(x) - exp(-x)) /
              (exp(x) + exp(-x))

Produces values between minus one and one.

### Softmax

Converts output logits into a probability
distribution over multiple classes.

    softmax(z_i) = exp(z_i) / sum(exp(z_j))

## Hyperparameters

Hyperparameters are configuration values
selected before or during model training.

They are different from trainable parameters
such as weights and biases.

### Learning Rate

Controls the magnitude of parameter updates.

A very high learning rate may cause unstable
training, while a very low learning rate may
result in slow convergence.

### Batch Size

The number of samples processed before a
typical parameter update.

### Epochs

The number of complete passes through the
training dataset.

### Number of Hidden Neurons

Controls the representational capacity
of the neural network.

### Activation Function

Determines the nonlinear transformation
performed by neurons.

### Optimizer

Determines how gradients are used to update
the trainable parameters.

### Dropout

A regularization technique that randomly
deactivates a fraction of neuron outputs
during training.

## Baseline Configuration

| Hyperparameter | Value |
|----------------|-------|
| Hidden layer 1 | 128 neurons |
| Hidden layer 2 | 64 neurons |
| Activation | ReLU |
| Output activation | Softmax |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Batch size | 128 |
| Epochs | 5 |
| Dropout | 0 |
| Random seed | 42 |

## Hyperparameter Experiments

Each configuration changes one factor
relative to the baseline.

| Experiment | Modification |
|------------|--------------|
| Baseline | Default configuration |
| Low Learning Rate | 0.0001 |
| High Learning Rate | 0.01 |
| Small Batch | 32 |
| Large Batch | 256 |
| Tanh Activation | Tanh |
| Sigmoid Activation | Sigmoid |
| SGD Optimizer | SGD |
| RMSprop Optimizer | RMSprop |
| Wider Network | 256 and 128 neurons |
| Dropout | 0.3 |
| More Epochs | 10 |

## Loss Function

Sparse Categorical Crossentropy is used
because Fashion-MNIST is a multiclass
classification dataset with integer labels.

For a sample with true class y:

    Loss = -log(predicted_probability_of_y)

## Evaluation Metrics

### Accuracy

    Accuracy = Correct predictions /
               Total predictions

### Precision

    Precision = TP / (TP + FP)

### Recall

    Recall = TP / (TP + FN)

### F1-Score

    F1 = 2 * Precision * Recall /
         (Precision + Recall)

### Confusion Matrix

A matrix representing the relationship
between actual and predicted class labels.

## Model Selection

All configurations are compared using their
final validation accuracy.

The configuration with the highest final
validation accuracy is selected.

The independent test dataset is used only
to evaluate the selected model.

## Algorithm

1. Import the required libraries.
2. Set the random seed.
3. Load Fashion-MNIST.
4. Normalize image pixel values.
5. Split training and validation data.
6. Define the feedforward neural network.
7. Define the baseline hyperparameters.
8. Create alternative configurations.
9. Train each configuration independently.
10. Record training and validation metrics.
11. Compare validation accuracy and loss.
12. Select the best-performing configuration.
13. Evaluate the selected model on test data.
14. Generate a classification report.
15. Generate a confusion matrix.
16. Visualize predictions.
17. Save results and the selected model.

## Complexity Analysis

Let:

- N = number of training samples
- E = number of epochs
- P = number of network parameters

Approximate training time complexity:

    O(E * N * P)

For multiple configurations:

    O(sum(E_i * N * P_i))

Model parameter storage complexity:

    O(P)

Additional memory is required for datasets,
activations, gradients and optimizer states.

## Applications

- Image classification
- Pattern recognition
- Medical diagnosis
- Fraud detection
- Customer classification
- Handwritten character recognition
- Predictive analytics

## Result

A feedforward neural network is implemented
using TensorFlow and Keras.

Different hyperparameter configurations are
compared using Fashion-MNIST.

The best configuration is selected using
validation accuracy and evaluated on the
independent test dataset.

Actual performance must be recorded after
executing the program.
