# Experiment 9: LSTM Time-Series Prediction - Output

## Execution Environment

- Programming Language: Python
- Framework: TensorFlow and Keras
- Dataset: International Airline Passengers
- Model: Stacked LSTM
- Execution Date: Record after execution

## Dataset Information

| Property | Value |
|----------|-------|
| Total observations | 144 |
| Start date | January 1949 |
| End date | December 1960 |
| Frequency | Monthly |
| Passenger units | Thousands |
| Look-back window | 12 months |

## Sample Dataset

| Month | Passengers |
|-------|------------|
| January 1949 | 112 |
| February 1949 | 118 |
| March 1949 | 132 |
| April 1949 | 129 |
| May 1949 | 121 |
| June 1949 | 135 |
| July 1949 | 148 |
| August 1949 | 148 |
| September 1949 | 136 |
| October 1949 | 119 |
| November 1949 | 104 |
| December 1949 | 118 |

## Original Time-Series Visualization

![Airline Passengers](./outputs/airline_passengers.png)

## Dataset Splitting

| Dataset | Observations | Sequences |
|---------|--------------|-----------|
| Training | 100 | 88 |
| Validation | 22 | 22 |
| Testing | 22 | 22 |
| Total | 144 | 132 |

Validation and test sequences may use
actual observations from earlier splits
as historical input.

## Input Shapes

    Training X: (88, 12, 1)
    Training y: (88,)

    Validation X: (22, 12, 1)
    Validation y: (22,)

    Testing X: (22, 12, 1)
    Testing y: (22,)

## Model Architecture

| Layer | Output Shape | Parameters |
|-------|--------------|------------|
| LSTM | (None, 12, 64) | 16896 |
| Dropout | (None, 12, 64) | 0 |
| LSTM | (None, 32) | 12416 |
| Dense | (None, 1) | 33 |

Total trainable parameters: 29345

[Model Summary](./outputs/model_summary.txt)

## Training Configuration

| Parameter | Value |
|-----------|-------|
| Optimizer | Adam |
| Learning rate | 0.001 |
| Loss | MSE |
| Maximum epochs | 150 |
| Batch size | 16 |
| Dropout | 0.2 |
| Early stopping patience | 20 |
| Random seed | 42 |

## Training Results

| Metric | Value |
|--------|-------|
| Epochs completed | Pending |
| Best validation epoch | Pending |
| Training time | Pending |
| Best validation loss | Pending |

[Training History](./outputs/training_history.csv)

## Training and Validation Loss

![Training Loss](./outputs/training_loss.png)

## Actual vs Predicted Passengers

![Actual vs Predicted](./outputs/actual_vs_predicted.png)

## Model Evaluation

All error metrics are calculated after
reversing normalization.

MAE and RMSE are expressed in
thousands of passengers.

| Metric | Training | Validation | Testing |
|--------|----------|------------|---------|
| MAE | Pending | Pending | Pending |
| MSE | Pending | Pending | Pending |
| RMSE | Pending | Pending | Pending |
| MAPE (%) | Pending | Pending | Pending |
| R2 | Pending | Pending | Pending |

## Baseline Model Comparison

| Model | MAE | RMSE | MAPE (%) | R2 |
|-------|-----|------|----------|----|
| LSTM | Pending | Pending | Pending | Pending |
| Naive | Pending | Pending | Pending | Pending |
| Seasonal Naive | Pending | Pending | Pending | Pending |

[Model Comparison](./outputs/model_comparison.csv)

![RMSE Comparison](./outputs/rmse_comparison.png)

A lower RMSE indicates better performance
on the evaluated forecasting task.

The LSTM is not assumed to outperform
the baseline models.

## Test Predictions

| Month | Actual | LSTM Prediction |
|-------|--------|-----------------|
| March 1959 | 406 | Pending |
| April 1959 | 396 | Pending |
| May 1959 | 420 | Pending |
| June 1959 | 472 | Pending |
| July 1959 | 548 | Pending |
| August 1959 | 559 | Pending |

[Test Predictions](./outputs/test_predictions.csv)

![Test Predictions](./outputs/test_predictions.png)

## Prediction Residuals

Residual is calculated as:

    Residual = Actual - Predicted

Positive residuals indicate
underprediction.

Negative residuals indicate
overprediction.

![Prediction Residuals](./outputs/prediction_residuals.png)

## Future Forecast

The trained LSTM recursively predicts
passenger numbers for January 1961
to December 1961.

| Month | Predicted Passengers |
|-------|----------------------|
| January 1961 | Pending |
| February 1961 | Pending |
| March 1961 | Pending |
| April 1961 | Pending |
| May 1961 | Pending |
| June 1961 | Pending |
| July 1961 | Pending |
| August 1961 | Pending |
| September 1961 | Pending |
| October 1961 | Pending |
| November 1961 | Pending |
| December 1961 | Pending |

[Future Forecast](./outputs/future_forecast.csv)

![Future Forecast](./outputs/future_forecast.png)

The future forecasts are model estimates,
not actual recorded passenger counts.

## Mathematical Example

Consider actual passenger counts:

    [100, 200, 300]

Predicted passenger counts:

    [110, 190, 320]

Absolute errors:

    [10, 10, 20]

MAE:

    (10 + 10 + 20) / 3

    MAE = 13.3333

MSE:

    (100 + 100 + 400) / 3

    MSE = 200

RMSE:

    sqrt(200)

    RMSE = 14.1421

MAPE:

    100 * ((10/100 + 10/200 + 20/300) / 3)

    MAPE = 7.2222%

These values are illustrative calculations,
not measured LSTM results.

## Generated Reports

- [Model Summary](./outputs/model_summary.txt)
- [Training History](./outputs/training_history.csv)
- [Test Predictions](./outputs/test_predictions.csv)
- [Model Comparison](./outputs/model_comparison.csv)
- [Future Forecast](./outputs/future_forecast.csv)
- [Scaler Parameters](./outputs/scaler_parameters.json)
- [Experiment Summary](./outputs/experiment_summary.json)

## Saved Model

    airline_lstm.keras

The saved Keras model can be reused
for inference with correctly normalized
12-month input sequences.

## Expected Observations

1. The airline dataset contains
   an increasing historical trend.

2. Monthly observations exhibit
   recurring seasonal patterns.

3. LSTM processes sequences of
   previous passenger counts.

4. The model generates continuous
   numerical predictions.

5. Chronological splitting prevents
   training on future target values.

6. Training-only normalization
   prevents preprocessing leakage.

7. Early stopping helps control
   overfitting.

8. Baseline comparisons help evaluate
   whether LSTM provides additional value.

9. Recursive future forecasts may
   accumulate prediction errors.

## Test Cases

### Test Case 1: Dataset Loading

Expected: 144 monthly observations
are loaded successfully.

### Test Case 2: Date Validation

Expected: Observations range from
January 1949 to December 1960.

### Test Case 3: Missing Values

Expected: Invalid or missing values
are detected.

### Test Case 4: Normalization

Expected: The scaler is fitted only
on training observations.

### Test Case 5: Sequence Generation

Expected: Each input contains
12 time steps and one feature.

### Test Case 6: Dataset Splitting

Expected: 88 training sequences,
22 validation sequences and
22 testing sequences.

### Test Case 7: Model Construction

Expected: The LSTM model contains
29345 trainable parameters.

### Test Case 8: Model Training

Expected: Training and validation
loss values are generated.

### Test Case 9: Prediction

Expected: The model produces
22 test predictions.

### Test Case 10: Evaluation

Expected: MAE, MSE, RMSE, MAPE
and R2 are calculated.

### Test Case 11: Baseline Comparison

Expected: LSTM, naive and seasonal
naive forecasts are compared.

### Test Case 12: Future Forecasting

Expected: Twelve predictions are
generated for the months of 1961.

### Test Case 13: Model Saving

Expected: The trained Keras model
is saved successfully.

## Limitations

- Only 144 monthly observations
  are available.

- The model may overfit because
  of the small dataset.

- The test evaluation is based on
  rolling one-step-ahead predictions.

- Future forecasts are recursive
  multi-step predictions.

- No actual 1961 values are available
  for future forecast evaluation.

- The model is not retrained using
  the validation and test observations
  before generating future forecasts.

- No forecast uncertainty intervals
  are calculated.

- Superior performance over simpler
  baselines is not guaranteed.

## Result

An LSTM neural network is implemented
for international airline passenger
time-series forecasting.

The model uses historical observations
to predict future passenger counts.

Performance is evaluated using
regression metrics and baseline
forecasting methods.

## Verification Status

Actual training, prediction and numerical
evaluation are pending execution.

Replace pending values with measured
results after running the program.
