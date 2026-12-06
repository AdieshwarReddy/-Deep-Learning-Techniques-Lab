# Experiment 6: Denoising Autoencoder Using MNIST

## Aim

To implement a convolutional denoising autoencoder
using the MNIST dataset and reconstruct clean
handwritten digit images from noisy images.

## Software Requirements

- Python
- TensorFlow
- Keras
- NumPy
- Pandas
- Matplotlib
- Google Colab or Jupyter Notebook

## Theory

### Autoencoder

An autoencoder is a neural network that learns
a compressed representation of input data and
attempts to reconstruct the original input.

An autoencoder consists of three main components:

1. Encoder
2. Latent representation
3. Decoder

### Encoder

The encoder transforms the input into a
lower-dimensional representation.

    z = f(Wx + b)

Where:

- x is the input.
- W represents weights.
- b represents bias.
- f is the activation function.
- z is the latent representation.

### Latent Representation

The latent representation is the compressed
representation of the input data.

It captures useful features required for
reconstructing the original input.

### Decoder

The decoder reconstructs the input using
the latent representation.

    x_hat = g(W'z + b')

Where x_hat represents the reconstructed output.

## Denoising Autoencoder

A denoising autoencoder learns to reconstruct
clean data from corrupted or noisy input data.

Unlike a conventional autoencoder, the input
and target are different.

- Input: Noisy image
- Target: Original clean image
- Output: Reconstructed image

## Gaussian Noise

Random Gaussian noise is added to normalized
MNIST images.

    noisy_image = clean_image + noise_factor * noise

The generated noise follows a standard
normal distribution.

Noise factor used:

    0.4

Pixel values are clipped between 0 and 1.

## Dataset

MNIST Handwritten Digit Dataset.

| Property | Value |
|----------|-------|
| Total images | 70000 |
| Training images | 54000 |
| Validation images | 6000 |
| Testing images | 10000 |
| Image dimensions | 28 x 28 |
| Channels | 1 |
| Digit classes | 10 |
| Original pixel range | 0-255 |
| Normalized pixel range | 0-1 |

Digit labels are not required for training
the autoencoder.

The clean images serve as reconstruction targets.

## Data Preprocessing

1. Load the MNIST dataset.
2. Convert images to float32.
3. Normalize pixel values between 0 and 1.
4. Reshape images to 28 x 28 x 1.
5. Divide the original training dataset into
   training and validation sets.
6. Generate Gaussian noise.
7. Add noise to the original images.
8. Clip noisy pixel values between 0 and 1.

## Model Architecture

### Encoder

| Layer | Output Shape | Activation |
|-------|--------------|------------|
| Input | 28 x 28 x 1 | None |
| Conv2D (32 filters) | 28 x 28 x 32 | ReLU |
| MaxPooling2D | 14 x 14 x 32 | None |
| Conv2D (16 filters) | 14 x 14 x 16 | ReLU |
| MaxPooling2D | 7 x 7 x 16 | None |
| Conv2D (4 filters) | 7 x 7 x 4 | ReLU |

### Decoder

| Layer | Output Shape | Activation |
|-------|--------------|------------|
| Latent input | 7 x 7 x 4 | None |
| Conv2D (16 filters) | 7 x 7 x 16 | ReLU |
| UpSampling2D | 14 x 14 x 16 | None |
| Conv2D (32 filters) | 14 x 14 x 32 | ReLU |
| UpSampling2D | 28 x 28 x 32 | None |
| Conv2D (1 filter) | 28 x 28 x 1 | Sigmoid |

All convolutional layers use 3 x 3 kernels
and same padding.

## Compression

Original input size:

    28 * 28 * 1 = 784 values

Latent representation size:

    7 * 7 * 4 = 196 values

Representation size reduction:

    ((784 - 196) / 784) * 100 = 75%

The latent representation contains 75% fewer
scalar values than the original input.

This does not directly establish a 75%
reduction in actual file storage size.

## Training Configuration

| Parameter | Value |
|-----------|-------|
| Optimizer | Adam |
| Learning rate | 0.001 |
| Loss function | Mean Squared Error |
| Metric | Mean Absolute Error |
| Maximum epochs | 30 |
| Batch size | 128 |
| Noise factor | 0.4 |
| Random seed | 42 |
| Early stopping patience | 5 |
| Trainable parameters | 11045 |

## Loss Function

Mean Squared Error measures the average
squared difference between original and
reconstructed pixel values.

    MSE = (1/N) * sum((x - x_hat)^2)

The objective is to minimize reconstruction error.

## Evaluation Metrics

### Mean Squared Error (MSE)

Measures the average squared pixel error.

Lower values indicate better reconstruction.

### Mean Absolute Error (MAE)

Measures the average absolute pixel error.

    MAE = (1/N) * sum(abs(x - x_hat))

Lower values indicate better reconstruction.

### Peak Signal-to-Noise Ratio (PSNR)

Measures reconstruction quality relative
to the maximum possible pixel value.

    PSNR = 10 * log10(MAX^2 / MSE)

For normalized images, MAX = 1.

Higher PSNR generally indicates better
pixel-level reconstruction.

### Structural Similarity Index (SSIM)

Measures structural similarity between
original and reconstructed images.

Higher values generally indicate greater
structural similarity.

A value of 1 indicates identical images.

## Algorithm

1. Import the required libraries.
2. Load the MNIST dataset.
3. Normalize and reshape the images.
4. Create training and validation datasets.
5. Generate random Gaussian noise.
6. Create noisy versions of the images.
7. Construct the encoder.
8. Construct the decoder.
9. Combine the encoder and decoder.
10. Compile the autoencoder using Adam.
11. Train using noisy inputs and clean targets.
12. Monitor validation reconstruction loss.
13. Reconstruct noisy testing images.
14. Compare noisy and reconstructed images.
15. Calculate MSE, MAE, PSNR and SSIM.
16. Visualize reconstruction performance.
17. Save the trained models and reports.

## Complexity Analysis

For a convolutional layer, approximate
computational complexity is:

    O(H * W * K^2 * Cin * Cout)

Where:

- H and W are output spatial dimensions.
- K is the convolution kernel size.
- Cin is the number of input channels.
- Cout is the number of output channels.

Total training complexity depends on the
number of layers, samples and epochs.

## Applications

- Image denoising
- Image restoration
- Medical image preprocessing
- Feature extraction
- Dimensionality reduction
- Anomaly detection
- Signal reconstruction
- Representation learning

## Advantages

- Learns useful representations automatically.
- Does not require manually assigned class labels.
- Can reconstruct corrupted input data.
- Supports nonlinear feature extraction.

## Limitations

- Reconstruction quality depends on training data.
- Important image details may be lost.
- Training requires computational resources.
- Performance may decrease on unfamiliar noise types.
- MNIST results do not establish performance
  on complex real-world photographs.

## Result

A convolutional denoising autoencoder is
implemented using TensorFlow and Keras.

The model learns to reconstruct clean
MNIST images from noisy inputs.

Reconstruction quality is evaluated using
MSE, MAE, PSNR and SSIM.

Actual results must be recorded after execution.
