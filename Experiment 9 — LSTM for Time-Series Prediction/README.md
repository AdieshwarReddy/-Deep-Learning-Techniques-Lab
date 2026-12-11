# Experiment 9: LSTM for Time-Series Prediction

## Aim

To implement a Long Short-Term Memory
(LSTM) neural network for predicting
international airline passenger numbers
using historical time-series data.

## Software Requirements

- Python
- TensorFlow
- Keras
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- Google Colab or Jupyter Notebook

## Theory

### Time-Series Data

A time series is a sequence of observations
recorded in chronological order.

Examples include:

- Stock prices
- Weather measurements
- Monthly sales
- Electricity consumption
- Airline passenger numbers

### Time-Series Components

1. Trend

   Long-term increase or decrease
   in the observed values.

2. Seasonality

   Patterns that repeat at regular
   time intervals.

3. Cyclical Variation

   Fluctuations occurring over
   longer, potentially irregular periods.

4. Irregular Variation

   Unpredictable changes or noise
   in the observed data.

## Recurrent Neural Network

A Recurrent Neural Network (RNN) is
a neural network designed to process
sequential information.

RNNs maintain a hidden state that
carries information from previous
time steps.

Traditional RNNs may experience
vanishing and exploding gradients
when learning long-term dependencies.

## Long Short-Term Memory

LSTM is a specialized recurrent neural
network architecture designed to learn
long-term dependencies in sequential data.

LSTM was introduced by Sepp Hochreiter
and Jurgen Schmidhuber in 1997.

LSTM uses a memory cell and gating
mechanisms to regulate information flow.

## LSTM Components

### 1. Forget Gate

Determines which information from the
previous cell state should be retained.

    ft = sigmoid(Wf * [ht-1, xt] + bf)

### 2. Input Gate

Determines which new information should
be added to the memory cell.

    it = sigmoid(Wi * [ht-1, xt] + bi)

### 3. Candidate Cell State

Generates candidate information that
may be added to the cell state.

    Ct_candidate = tanh(Wc * [ht-1, xt] + bc)

### 4. Cell State

Updates the memory using retained
information and new candidate values.

    Ct = ft * Ct-1 + it * Ct_candidate

The multiplications are element-wise.

### 5. Output Gate

Determines which information from the
cell state contributes to the hidden state.

    ot = sigmoid(Wo * [ht-1, xt] + bo)

### 6. Hidden State

Produces the output representation
at the current time step.

    ht = ot * tanh(Ct)

## Dataset

International Airline Passengers Dataset.

The dataset contains monthly totals
of international airline passengers
from January 1949 to December 1960.

Passenger counts are expressed
in thousands.

| Property | Value |
|----------|-------|
| Start date | January 1949 |
| End date | December 1960 |
| Total observations | 144 |
| Frequency | Monthly |
| Input feature | Passenger count |
| Forecast target | Next month's passengers |
| Seasonal period | 12 months |

Dataset source:

https://raw.githubusercontent.com/jbrownlee/Datasets/master/airline-passengers.csv

## Data Preprocessing

1. Load the dataset.
2. Convert month values to datetime.
3. Sort observations chronologically.
4. Validate monthly observations.
5. Check for missing values.
6. Divide data into chronological splits.
7. Fit MinMaxScaler on training data only.
8. Normalize the passenger counts.
9. Create sequences of 12 observations.
10. Reshape data for LSTM input.

## Data Splitting

| Dataset | Observations |
|---------|--------------|
| Training | 100 |
| Validation | 22 |
| Testing | 22 |
| Total | 144 |

The observations are divided
chronologically rather than randomly.

Training data is used to learn parameters.

Validation data is used for early stopping.

Test data is reserved for final evaluation.

## Min-Max Normalization

Min-Max normalization transforms
training values into a specified range.

    X_scaled = (X - Xmin) / (Xmax - Xmin)

The scaler is fitted only on the
training dataset to prevent data leakage.

Validation and testing values may fall
outside the training range.

## Sliding Window Technique

A sliding window converts time-series
observations into supervised learning
examples.

For a window size of 12:

    Input: Months 1 to 12
    Target: Month 13

    Input: Months 2 to 13
    Target: Month 14

    Input: Months 3 to 14
    Target: Month 15

The model uses the previous 12 months
to predict the next month's value.

## Input Shape

LSTM input is a three-dimensional tensor.

    (Samples, Time Steps, Features)

For this experiment:

    (Samples, 12, 1)

## Model Architecture

    Input Layer (12, 1)
           |
           v
    LSTM Layer (64 units)
           |
           v
    Dropout Layer (0.2)
           |
           v
    LSTM Layer (32 units)
           |
           v
    Dense Layer (1 unit)
           |
           v
    Predicted Passenger Count

The first LSTM layer returns sequences
to the second LSTM layer.

The second LSTM layer returns its
final hidden state.

The output layer uses linear activation
for continuous-value prediction.

## Model Parameters

| Layer | Parameters |
|-------|------------|
| LSTM (64 units) | 16896 |
| Dropout | 0 |
| LSTM (32 units) | 12416 |
| Dense (1 unit) | 33 |
| Total | 29345 |

LSTM parameter formula:

    Parameters = 4 * U * (F + U + 1)

Where:

- U = Number of LSTM units
- F = Number of input features

## Training Configuration

| Parameter | Value |
|-----------|-------|
| Look-back window | 12 |
| First LSTM units | 64 |
| Second LSTM units | 32 |
| Dropout rate | 0.2 |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Loss function | MSE |
| Maximum epochs | 150 |
| Batch size | 16 |
| Early stopping patience | 20 |
| Random seed | 42 |

## Evaluation Metrics

### Mean Absolute Error

MAE measures the average absolute
difference between actual and
predicted values.

    MAE = sum(abs(y - y_pred)) / N

### Mean Squared Error

MSE measures the average squared
prediction error.

    MSE = sum((y - y_pred)^2) / N

### Root Mean Squared Error

RMSE is the square root of MSE.

    RMSE = sqrt(MSE)

### Mean Absolute Percentage Error

MAPE measures average absolute
percentage prediction error.

    MAPE = 100 * mean(abs((y-y_pred)/y))

MAPE is undefined when an actual
value equals zero.

The airline dataset contains
positive passenger counts.

### R-Squared Score

R-squared measures performance
relative to a constant-mean predictor.

    R2 = 1 - SS_res / SS_tot

R-squared can be negative.

## Baseline Models

The LSTM model is compared with
two simple forecasting baselines.

### Naive Forecast

Predicts the next observation using
the immediately preceding observation.

    y_pred(t) = y(t-1)

### Seasonal Naive Forecast

Predicts the next observation using
the corresponding month of the
previous year.

    y_pred(t) = y(t-12)

The baselines help determine whether
the LSTM provides meaningful
forecasting improvements.

## One-Step-Ahead Prediction

The test evaluation uses actual
historical observations available
before each forecast date.

Each prediction estimates the
next month's passenger count.

This is not equivalent to forecasting
the entire test period from a
single starting date.

## Future Forecasting

Recursive forecasting is used to
predict the next 12 months beyond
December 1960.

Each predicted value is added to
the input window to generate
the following prediction.

Recursive forecasts may accumulate
errors over multiple time steps.

No actual 1961 observations are
provided by this dataset.

## Algorithm

1. Import required libraries.
2. Set random seeds.
3. Download the airline dataset.
4. Validate chronological observations.
5. Split data into train, validation and test.
6. Fit the scaler using training data.
7. Transform all observations.
8. Generate sliding-window sequences.
9. Construct the stacked LSTM model.
10. Compile using Adam and MSE.
11. Train using early stopping.
12. Predict validation and test values.
13. Reverse the normalization.
14. Calculate evaluation metrics.
15. Compare with baseline forecasts.
16. Generate future predictions.
17. Visualize actual and predicted values.
18. Save the model and evaluation reports.

## Complexity Analysis

Let:

- N = Number of training sequences
- T = Number of time steps
- H = Number of hidden units
- D = Number of input features
- E = Number of epochs

Approximate single-layer LSTM
training complexity:

    O(E * N * T * H * (D + H))

Actual training complexity depends
on the complete network architecture,
backpropagation and hardware.

## Applications

- Airline passenger forecasting
- Financial time-series analysis
- Weather forecasting
- Demand prediction
- Energy consumption forecasting
- Traffic forecasting
- Sales prediction
- Supply chain planning

## Advantages

- Learns sequential relationships.
- Supports long-term dependencies.
- Models nonlinear patterns.
- Uses gating mechanisms to regulate memory.

## Limitations

- Requires computational resources.
- May overfit small datasets.
- Recursive forecasts accumulate errors.
- Does not automatically guarantee
  better results than simpler models.
- Cannot reliably predict unexpected
  external events using historical
  passenger counts alone.

## Result

An LSTM-based time-series forecasting
model is implemented using the
International Airline Passengers dataset.

The model predicts monthly passenger
numbers using the preceding 12 months.

Performance is evaluated using MAE,
MSE, RMSE, MAPE and R-squared.

Actual results must be recorded
after executing the program.

## References

1. Hochreiter and Schmidhuber,
   Long Short-Term Memory, 1997.

   https://doi.org/10.1162/neco.1997.9.8.1735

2. TensorFlow LSTM Documentation.

   https://www.tensorflow.org/api_docs/python/tf/keras/layers/LSTM

3. Airline Passengers Dataset.

   https://github.com/jbrownlee/Datasets

4. Scikit-learn MinMaxScaler.

   https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.MinMaxScaler.html
