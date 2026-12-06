# Experiment 6: Denoising Autoencoder - Output

## Execution Environment

- Programming Language: Python
- Framework: TensorFlow and Keras
- Dataset: MNIST
- Model: Convolutional Denoising Autoencoder
- Execution Date: Record after execution

## Dataset Information

| Property | Value |
|----------|-------|
| Total images | 70000 |
| Training images | 54000 |
| Validation images | 6000 |
| Testing images | 10000 |
| Image dimensions | 28 x 28 |
| Channels | 1 |
| Noise type | Gaussian |
| Noise factor | 0.4 |

## Original and Noisy Images

![Original and Noisy Images](./outputs/original_vs_noisy.png)

## Model Architecture

| Property | Value |
|----------|-------|
| Input shape | 28 x 28 x 1 |
| Latent shape | 7 x 7 x 4 |
| Output shape | 28 x 28 x 1 |
| Trainable parameters | 11045 |
| Optimizer | Adam |
| Loss function | Mean Squared Error |

[Complete Model Summary](./outputs/model_summary.txt)

## Latent Representation

Original input values:

    28 * 28 * 1 = 784

Latent representation values:

    7 * 7 * 4 = 196

Representation reduction:

    ((784 - 196) / 784) * 100 = 75%

![Latent Representation](./outputs/latent_representation.png)

## Training Configuration

| Parameter | Value |
|-----------|-------|
| Maximum epochs | 30 |
| Batch size | 128 |
| Learning rate | 0.001 |
| Random seed | 42 |
| Early stopping patience | 5 |

## Training Performance

| Metric | Value |
|--------|-------|
| Epochs completed | Pending |
| Final training loss | Pending |
| Best validation loss | Pending |

![Training Loss](./outputs/training_loss.png)

[Training History](./outputs/training_history.csv)

## Image Reconstruction

The generated visualization contains:

- Row 1: Original clean MNIST images
- Row 2: Noisy MNIST images
- Row 3: Reconstructed MNIST images

![Reconstructed Images](./outputs/image_reconstruction.png)

## Reconstruction Error

![Reconstruction Error](./outputs/reconstruction_error.png)

## Reconstruction Quality Comparison

| Metric | Noisy Images | Reconstructed Images |
|--------|--------------|----------------------|
| MSE | Pending | Pending |
| MAE | Pending | Pending |
| PSNR (dB) | Pending | Pending |
| SSIM | Pending | Pending |

[Reconstruction Metrics](./outputs/reconstruction_metrics.csv)

## MSE Comparison

![MSE Comparison](./outputs/mse_comparison.png)

## MAE Comparison

![MAE Comparison](./outputs/mae_comparison.png)

## PSNR Comparison

![PSNR Comparison](./outputs/psnr_db_comparison.png)

## SSIM Comparison

![SSIM Comparison](./outputs/ssim_comparison.png)

## Reconstruction Improvement

MSE improvement percentage:

    ((Noisy MSE - Reconstructed MSE)
    / Noisy MSE) * 100

Measured improvement: Pending execution.

## Expected Observations

1. Gaussian noise corrupts the original images.
2. The encoder extracts useful image features.
3. The latent representation contains fewer
   scalar values than the original input.
4. The decoder reconstructs images from
   the latent representation.
5. Successful denoising should reduce
   reconstruction error.
6. Reconstructed images should generally
   achieve higher PSNR and SSIM values
   than noisy images.

These are expected observations, not
verified experimental measurements.

## Test Cases

### Test Case 1: Dataset Loading

Expected: 70000 MNIST images are available.

### Test Case 2: Dataset Splitting

Expected: 54000 training, 6000 validation
and 10000 testing images.

### Test Case 3: Normalization

Expected: Pixel values between 0 and 1.

### Test Case 4: Noise Generation

Expected: Gaussian noise is added and
pixel values remain within valid bounds.

### Test Case 5: Encoder Output

Expected: Latent shape of 7 x 7 x 4.

### Test Case 6: Decoder Output

Expected: Output shape of 28 x 28 x 1.

### Test Case 7: Model Parameters

Expected: 11045 trainable parameters.

### Test Case 8: Reconstruction

Expected: 10000 reconstructed test images.

### Test Case 9: Evaluation

Expected: MSE, MAE, PSNR and SSIM
are calculated.

### Test Case 10: Model Saving

Expected: Autoencoder, encoder and
decoder models are saved.

## Generated Reports

- [Experiment Summary](./outputs/experiment_summary.json)
- [Training History](./outputs/training_history.csv)
- [Reconstruction Metrics](./outputs/reconstruction_metrics.csv)
- [Model Summary](./outputs/model_summary.txt)

## Saved Models

- denoising_autoencoder.keras
- encoder.keras
- decoder.keras

Large model files may be excluded from
GitHub using the repository .gitignore.

## Limitations

- Only MNIST handwritten digits are used.
- Only Gaussian noise is evaluated.
- The model may not generalize to other
  image datasets or corruption types.
- Reconstruction can remove fine details.

## Result

A convolutional denoising autoencoder
is implemented for MNIST image reconstruction.

The encoder reduces the input representation
from 784 values to 196 latent values.

Reconstruction quality is evaluated using
MSE, MAE, PSNR and SSIM.

## Verification Status

Actual training and execution are pending.

Replace pending values with measured
results after executing the program.
