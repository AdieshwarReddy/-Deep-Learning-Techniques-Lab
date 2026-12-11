# Experiment 10: Image Classification Using AlexNet and GoogLeNet

## Aim

To implement AlexNet and GoogLeNet
convolutional neural network architectures
for image classification and compare
their performance using CIFAR-10.

## Software Requirements

- Python
- TensorFlow
- Keras
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Google Colab GPU recommended

## Theory

### Image Classification

Image classification is a computer
vision task that assigns an image
to a predefined category.

A classification model learns visual
features from labeled training images
and predicts classes for unseen images.

## Convolutional Neural Network

A Convolutional Neural Network (CNN)
is a deep learning architecture
designed to process spatial data
such as images.

CNNs automatically learn features
including edges, textures, shapes
and complex object representations.

## Components of CNN

### Convolutional Layer

Applies trainable filters to input
images or feature maps.

### ReLU Activation

Introduces nonlinearity.

    f(x) = max(0, x)

### Max Pooling

Reduces spatial dimensions by
selecting maximum values within
local regions.

### Fully Connected Layer

Combines extracted features to
perform classification.

### Dropout

Randomly removes a proportion of
activations during training to
reduce overfitting.

### Softmax

Converts output logits into
class probabilities.

    Softmax(zi) = exp(zi) / sum(exp(zj))

## Dataset

CIFAR-10 is a standard image
classification dataset containing
60,000 color images.

| Property | Value |
|----------|-------|
| Total images | 60000 |
| Original training images | 50000 |
| Testing images | 10000 |
| Image height | 32 |
| Image width | 32 |
| Color channels | 3 |
| Number of classes | 10 |
| Image format | RGB |

## CIFAR-10 Classes

1. Airplane
2. Automobile
3. Bird
4. Cat
5. Deer
6. Dog
7. Frog
8. Horse
9. Ship
10. Truck

## Dataset Splitting

| Dataset | Images |
|---------|--------|
| Training | 45000 |
| Validation | 5000 |
| Testing | 10000 |

A stratified split is used to
preserve class proportions.

Both architectures use the same
training, validation and test splits.

## Data Preprocessing

1. Load CIFAR-10.
2. Convert pixel values to float32.
3. Normalize pixel values to [0, 1].
4. Flatten class label arrays.
5. Create stratified validation split.
6. Apply training-only augmentation.
7. Resize images inside the models.

## Data Augmentation

Training images are randomly
transformed to improve generalization.

The transformations include:

- Horizontal flipping
- Small rotations
- Small translations

Validation and test images are not
randomly augmented.

## Part A: AlexNet

AlexNet is a convolutional neural
network introduced by Alex Krizhevsky,
Ilya Sutskever and Geoffrey Hinton
in 2012.

AlexNet won the ImageNet Large Scale
Visual Recognition Challenge in 2012.

The original architecture contains
five convolutional layers and three
fully connected layers.

## Features of AlexNet

- Deep convolutional architecture
- ReLU activation
- Max pooling
- Dropout regularization
- GPU-based training
- Fully connected classification layers

## Original AlexNet Architecture

    Input Image
          |
          v
    Convolution Layer 1
          |
          v
    Max Pooling
          |
          v
    Convolution Layer 2
          |
          v
    Max Pooling
          |
          v
    Convolution Layer 3
          |
          v
    Convolution Layer 4
          |
          v
    Convolution Layer 5
          |
          v
    Max Pooling
          |
          v
    Fully Connected Layer 1
          |
          v
    Fully Connected Layer 2
          |
          v
    Softmax Classification

## Modified AlexNet Architecture

This experiment implements a
CIFAR-10-adapted AlexNet architecture.

The original architecture is modified
to reduce computational requirements.

| Layer | Configuration |
|-------|---------------|
| Input | 32 x 32 x 3 |
| Resize | 64 x 64 x 3 |
| Conv1 | 64 filters, 5 x 5 |
| MaxPooling | 2 x 2 |
| Conv2 | 192 filters, 3 x 3 |
| MaxPooling | 2 x 2 |
| Conv3 | 384 filters, 3 x 3 |
| Conv4 | 256 filters, 3 x 3 |
| Conv5 | 256 filters, 3 x 3 |
| MaxPooling | 2 x 2 |
| Flatten | Feature vector |
| Dense1 | 512 units |
| Dropout | 0.5 |
| Dense2 | 256 units |
| Dropout | 0.5 |
| Output | 10 classes, Softmax |

This is an educational adaptation,
not an exact reproduction of the
original ImageNet AlexNet.

## Part B: GoogLeNet

GoogLeNet is a deep convolutional
neural network introduced by
Christian Szegedy and colleagues.

GoogLeNet won the ImageNet
classification challenge in 2014.

It is also known as Inception v1.

## Features of GoogLeNet

- Inception modules
- Parallel convolution operations
- Multi-scale feature extraction
- 1 x 1 convolutions
- Global average pooling
- Efficient parameter utilization

## Inception Module

An Inception module processes
the same input through multiple
parallel branches.

The branches typically contain:

1. 1 x 1 convolution
2. 1 x 1 followed by 3 x 3 convolution
3. 1 x 1 followed by 5 x 5 convolution
4. Max pooling followed by 1 x 1 convolution

The branch outputs are concatenated
along the channel dimension.

## Purpose of 1 x 1 Convolution

A 1 x 1 convolution combines
information across input channels.

It can reduce channel dimensions
before expensive 3 x 3 and 5 x 5
convolution operations.

This reduces computational cost.

## Inception Architecture

    Input Feature Map
           |
           |
    -------------------------------
    |       |         |           |
    1x1     1x1       1x1       MaxPool
    Conv    Conv      Conv         |
    |       |         |           1x1
    |       3x3       5x5         Conv
    |       Conv      Conv         |
    |       |         |            |
    -------------------------------
           |
      Concatenation
           |
      Output Feature Map

## Modified GoogLeNet Architecture

The experiment uses a CIFAR-10-adapted
GoogLeNet model containing nine
Inception modules.

| Stage | Configuration |
|-------|---------------|
| Input | 32 x 32 x 3 |
| Resize | 64 x 64 x 3 |
| Stem | Convolution and pooling |
| Inception 3a | 256 output channels |
| Inception 3b | 480 output channels |
| MaxPooling | Spatial reduction |
| Inception 4a | 512 output channels |
| Inception 4b | 512 output channels |
| Inception 4c | 512 output channels |
| Inception 4d | 528 output channels |
| Inception 4e | 832 output channels |
| MaxPooling | Spatial reduction |
| Inception 5a | 832 output channels |
| Inception 5b | 1024 output channels |
| GlobalAveragePooling | 1024 features |
| Dropout | 0.4 |
| Output | 10 classes, Softmax |

The original GoogLeNet auxiliary
classification heads are omitted
to simplify the laboratory experiment.

## Global Average Pooling

Global average pooling calculates
the average value of each feature map.

Unlike flattening followed by large
fully connected layers, it can
significantly reduce parameter count.

## AlexNet vs GoogLeNet

| Feature | AlexNet | GoogLeNet |
|---------|---------|-----------|
| Introduction year | 2012 | 2014 |
| Original depth | 8 learned layers | 22 layers |
| Architecture | Sequential | Inception-based |
| Feature extraction | Sequential convolutions | Parallel multi-scale convolutions |
| Classification head | Fully connected | Global average pooling |
| Original parameters | About 60 million | About 6-7 million |
| Original dataset | ImageNet | ImageNet |

The original parameter counts do
not represent the modified models
implemented in this experiment.

Actual model parameter counts are
calculated during execution.

## Training Configuration

| Parameter | Value |
|-----------|-------|
| Dataset | CIFAR-10 |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Loss | Sparse Categorical Crossentropy |
| Maximum epochs | 20 |
| Batch size | 64 |
| Early stopping patience | 5 |
| Random seed | 42 |
| Output classes | 10 |

Both models are trained from scratch.

No pretrained ImageNet weights
are used in this experiment.

## Loss Function

Sparse Categorical Crossentropy
is used for multi-class classification
with integer class labels.

For one training sample:

    Loss = -log(p_true)

Where p_true is the predicted
probability of the correct class.

## Evaluation Metrics

### Accuracy

    Accuracy = Correct Predictions / Total Predictions

### Precision

    Precision = TP / (TP + FP)

### Recall

    Recall = TP / (TP + FN)

### F1 Score

    F1 = 2 * Precision * Recall /
         (Precision + Recall)

### Confusion Matrix

A confusion matrix compares actual
class labels with predicted labels.

Rows represent actual classes.

Columns represent predicted classes.

Macro-averaged precision, recall
and F1 score give equal importance
to each class.

## Algorithm

1. Import required libraries.
2. Load the CIFAR-10 dataset.
3. Normalize image pixel values.
4. Create training and validation splits.
5. Construct the modified AlexNet model.
6. Compile the model using Adam.
7. Train AlexNet using training data.
8. Evaluate AlexNet on testing data.
9. Construct Inception modules.
10. Construct the modified GoogLeNet model.
11. Compile GoogLeNet using Adam.
12. Train GoogLeNet.
13. Evaluate GoogLeNet on testing data.
14. Generate classification reports.
15. Generate confusion matrices.
16. Compare accuracy, loss and training time.
17. Compare model parameter counts.
18. Visualize sample predictions.
19. Save trained models and reports.

## Complexity Analysis

Approximate convolution complexity:

    O(H * W * K^2 * Cin * Cout)

Where:

- H = Output height
- W = Output width
- K = Kernel size
- Cin = Input channels
- Cout = Output channels

Inception modules contain multiple
convolution branches.

Their computational cost is the
combined cost of those branches.

Parameter count alone does not
determine inference or training speed.

## Applications

- Medical image classification
- Industrial quality inspection
- Plant disease identification
- Wildlife image classification
- Automated image categorization
- Agricultural monitoring
- Product recognition
- Computer vision research

## Advantages of AlexNet

- Straightforward architecture.
- Easy to understand and implement.
- Learns hierarchical image features.
- Demonstrates deep CNN classification.

## Advantages of GoogLeNet

- Multi-scale feature extraction.
- Efficient use of convolution filters.
- Reduced dependence on large
  fully connected layers.
- Demonstrates modular CNN design.

## Limitations

- Training requires computational resources.
- Models may overfit.
- Accuracy depends on dataset quality.
- Modified architectures differ from
  original ImageNet implementations.
- Equal training settings do not guarantee
  equally optimized model configurations.
- Training time depends on hardware.

## Result

Modified AlexNet and GoogLeNet
architectures are implemented for
CIFAR-10 image classification.

Their classification performance
is compared using accuracy, loss,
precision, recall, F1 score,
parameter count and training time.

Actual results must be recorded
after executing both programs.

## References

1. ImageNet Classification with Deep
   Convolutional Neural Networks, 2012.

   https://papers.nips.cc/paper/4824-imagenet-classification-with-deep-convolutional-neural-networks

2. Going Deeper with Convolutions, 2014.

   https://arxiv.org/abs/1409.4842

3. CIFAR-10 Dataset.

   https://www.cs.toronto.edu/~kriz/cifar.html

4. TensorFlow Documentation.

   https://www.tensorflow.org/
