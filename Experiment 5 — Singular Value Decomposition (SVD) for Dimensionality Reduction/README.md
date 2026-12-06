# Experiment 5: Singular Value Decomposition

## Aim

To study and implement Singular Value
Decomposition (SVD) for dimensionality
reduction and evaluate classification
performance using Logistic Regression.

To visualize the distribution of accuracy
scores for different numbers of dimensions
using box-and-whisker plots.

## Software Requirements

- Python
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- Google Colab or Jupyter Notebook

## Theory

### Dimensionality Reduction

Dimensionality reduction is the process
of reducing the number of input features
while preserving useful information
present in the original dataset.

It helps reduce computational complexity,
remove redundant information and improve
data visualization.

### Singular Value Decomposition

Singular Value Decomposition is a matrix
factorization technique that decomposes
a matrix into three matrices.

    A = U * S * V.T

Where:

- A is the original data matrix.
- U contains left singular vectors.
- S contains singular values.
- V.T contains right singular vectors.

The singular values are arranged in
descending order.

Larger singular values represent
directions with greater matrix energy.

## Truncated Singular Value Decomposition

Truncated SVD retains only the first
k singular components.

    A_k = U_k * S_k * V_k.T

The reduced feature representation is:

    X_reduced = X * V_k

Where k is the number of retained
components.

## Applications of SVD

- Dimensionality reduction
- Image compression
- Noise reduction
- Recommendation systems
- Natural language processing
- Information retrieval
- Feature extraction
- Latent Semantic Analysis

## Dataset

Breast Cancer Wisconsin Diagnostic Dataset.

The dataset is available through the
Scikit-learn library.

| Property | Value |
|----------|-------|
| Total samples | 569 |
| Original features | 30 |
| Target classes | 2 |
| Malignant samples | 212 |
| Benign samples | 357 |
| Training samples | 455 |
| Testing samples | 114 |

Target classes:

- 0: Malignant
- 1: Benign

This dataset is used for educational
machine learning experimentation.

The resulting model is not intended
for clinical diagnosis.

## Data Preprocessing

1. Load the dataset.
2. Separate features and target labels.
3. Split data into training and testing sets.
4. Standardize the input features.
5. Apply Truncated SVD.
6. Train a Logistic Regression model.

Standardization formula:

    X_scaled = (X - mean) / standard_deviation

StandardScaler and SVD are fitted within
each cross-validation training fold.

This prevents information leakage from
validation and testing data.

## Logistic Regression

Logistic Regression is a supervised
machine learning algorithm used for
classification.

The linear prediction equation is:

    z = w.T * x + b

The sigmoid function is:

    p = 1 / (1 + exp(-z))

Classification is performed using
predicted class probabilities.

## Dimensions Evaluated

The following numbers of SVD components
are evaluated:

    1, 2, 3, 4, 5, 6, 7,
    8, 9, 10, 15, 20, 25, 30

The performance is also compared with
a baseline Logistic Regression model
without dimensionality reduction.

## Cross-Validation

Repeated Stratified K-Fold Cross-Validation
is used to evaluate model performance.

| Parameter | Value |
|-----------|-------|
| Number of folds | 5 |
| Number of repetitions | 3 |
| Scores per configuration | 15 |
| Random seed | 42 |

Stratification preserves class proportions
as closely as possible in each fold.

Cross-validation is performed only on
the training dataset.

The best number of components is selected
using mean cross-validation accuracy.

## Box-and-Whisker Plot

A box-and-whisker plot represents the
distribution of numerical observations.

It displays:

- First quartile (Q1)
- Median (Q2)
- Third quartile (Q3)
- Interquartile range
- Whiskers
- Potential outliers

The interquartile range is:

    IQR = Q3 - Q1

The default Matplotlib whiskers extend
to the most extreme observations within
1.5 times the interquartile range.

In this experiment, each box represents
the distribution of cross-validation
accuracy scores for one SVD configuration.

## Explained Variance Ratio

Explained variance ratio measures the
proportion of feature variance represented
by a transformed component.

Cumulative explained variance is used
to examine how much variance is retained
as more components are included.

High explained variance does not always
guarantee high classification accuracy.

## Classification Pipeline

    Original Dataset
           |
           v
    StandardScaler
           |
           v
    Truncated SVD
           |
           v
    Logistic Regression
           |
           v
    Predicted Class

## Evaluation Metrics

- Mean cross-validation accuracy
- Standard deviation of accuracy
- Testing accuracy
- Precision
- Recall
- F1-score
- Confusion matrix
- Feature reduction percentage
- Explained variance ratio

## Feature Reduction Percentage

    Reduction = ((D - K) / D) * 100

Where:

- D is the original feature count.
- K is the retained feature count.

For example, reducing 30 features to
10 components produces:

    Reduction = ((30 - 10) / 30) * 100

    Reduction = 66.67%

## Algorithm

1. Import the required Python libraries.
2. Load the Breast Cancer Wisconsin dataset.
3. Separate input features and target labels.
4. Split the dataset into training and testing sets.
5. Define a baseline classification pipeline.
6. Evaluate the baseline using cross-validation.
7. Define different numbers of SVD components.
8. Create an SVD and Logistic Regression pipeline.
9. Evaluate each configuration using cross-validation.
10. Calculate mean and standard deviation of accuracy.
11. Generate box-and-whisker plots.
12. Select the best number of components.
13. Train the selected pipeline on training data.
14. Evaluate the model on independent testing data.
15. Generate class predictions.
16. Generate confusion matrix and classification report.
17. Analyze singular values and explained variance.
18. Visualize the dataset in two dimensions.
19. Save experimental results.

## Complexity Analysis

Let:

- N = number of samples
- D = number of original features
- K = number of retained components

For a dense matrix, conventional full
SVD requires approximately:

    O(N * D * min(N, D))

Randomized Truncated SVD can reduce
computational requirements when K is
much smaller than D.

Its actual complexity depends on the
algorithm, oversampling and iterations.

Transforming data into K dimensions
requires approximately:

    O(N * D * K)

The reduced feature matrix requires:

    O(N * K)

storage.

## Advantages

- Reduces the number of features.
- Removes redundant information.
- Supports low-dimensional visualization.
- Can reduce storage requirements.
- Can improve computational efficiency.
- Supports approximate matrix reconstruction.

## Limitations

- Components may be difficult to interpret.
- Important predictive information may be lost.
- SVD is a linear transformation.
- Selecting the number of components is important.
- High explained variance does not guarantee
  improved classification performance.

## Result

Singular Value Decomposition is implemented
for dimensionality reduction.

Logistic Regression is evaluated using
different numbers of retained components.

Accuracy distributions, singular values,
explained variance and classification
results are analyzed.

Actual experimental results must be
recorded after executing the program.
