"""
Experiment 9: LSTM Time-Series Prediction

Predict monthly international airline
passenger numbers using an LSTM network.
"""

from pathlib import Path
import json
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import tensorflow as tf

from tensorflow.keras.models import Sequential

from tensorflow.keras.layers import (
    Input,
    LSTM,
    Dense,
    Dropout
)

from tensorflow.keras.callbacks import (
    EarlyStopping
)

from sklearn.preprocessing import MinMaxScaler

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    mean_absolute_percentage_error,
    r2_score
)


# 1. Configuration

SEED = 42
LOOK_BACK = 12
EPOCHS = 150
BATCH_SIZE = 16
LEARNING_RATE = 0.001
FUTURE_MONTHS = 12

TRAIN_SIZE = 100
VALIDATION_SIZE = 22

DATASET_URL = (
    "https://raw.githubusercontent.com/"
    "jbrownlee/Datasets/master/"
    "airline-passengers.csv"
)

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "datasets"
OUTPUT_DIR = BASE_DIR / "outputs"

DATA_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

tf.keras.utils.set_random_seed(SEED)


# 2. Load dataset

def load_dataset():

    dataset_path = (
        DATA_DIR / "airline-passengers.csv"
    )

    if dataset_path.exists():

        dataframe = pd.read_csv(dataset_path)

    else:

        print("Downloading airline dataset...")

        dataframe = pd.read_csv(DATASET_URL)

        dataframe.to_csv(
            dataset_path,
            index=False
        )

    required_columns = {"Month", "Passengers"}

    if not required_columns.issubset(
        dataframe.columns
    ):

        raise ValueError(
            "Dataset must contain Month "
            "and Passengers columns."
        )

    dataframe["Month"] = pd.to_datetime(
        dataframe["Month"],
        errors="raise"
    )

    dataframe["Passengers"] = pd.to_numeric(
        dataframe["Passengers"],
        errors="raise"
    )

    dataframe = dataframe.sort_values(
        "Month"
    ).reset_index(drop=True)

    if dataframe.isnull().any().any():

        raise ValueError(
            "Dataset contains missing values."
        )

    values = dataframe["Passengers"].to_numpy()

    if not np.isfinite(values).all():

        raise ValueError(
            "Passenger values must be finite."
        )

    if (values <= 0).any():

        raise ValueError(
            "Passenger counts must be positive."
        )

    expected_dates = pd.date_range(
        start="1949-01-01",
        end="1960-12-01",
        freq="MS"
    )

    if not pd.DatetimeIndex(
        dataframe["Month"]
    ).equals(expected_dates):

        raise ValueError(
            "Expected 144 consecutive months "
            "from January 1949 to December 1960."
        )

    print("\nDataset Information")

    print(dataframe.head())

    print("\nTotal Observations:", len(dataframe))

    print(
        "Start Date:",
        dataframe["Month"].iloc[0]
    )

    print(
        "End Date:",
        dataframe["Month"].iloc[-1]
    )

    print("\nStatistical Summary")

    print(dataframe["Passengers"].describe())

    return dataframe


# 3. Visualize original dataset

def plot_original_dataset(dataframe):

    plt.figure(figsize=(13, 6))

    plt.plot(
        dataframe["Month"],
        dataframe["Passengers"],
        label="Monthly Passengers"
    )

    plt.xlabel("Year")
    plt.ylabel("Passengers (Thousands)")

    plt.title(
        "International Airline Passengers "
        "(1949-1960)"
    )

    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "airline_passengers.png",
        dpi=150
    )

    plt.close()


# 4. Create sliding-window sequences

def create_sequences(values, look_back):

    X = []
    y = []
    target_indices = []

    for index in range(
        look_back,
        len(values)
    ):

        X.append(
            values[index-look_back:index]
        )

        y.append(values[index, 0])

        target_indices.append(index)

    return (
        np.asarray(X, dtype=np.float32),
        np.asarray(y, dtype=np.float32),
        np.asarray(target_indices)
    )


# 5. Prepare chronological datasets

def prepare_data(dataframe):

    values = dataframe[
        ["Passengers"]
    ].to_numpy(dtype=np.float32)

    train_end = TRAIN_SIZE

    validation_end = (
        TRAIN_SIZE + VALIDATION_SIZE
    )

    # Fit scaler only on training observations

    scaler = MinMaxScaler(
        feature_range=(0, 1)
    )

    scaler.fit(values[:train_end])

    scaled_values = scaler.transform(values)

    X, y, indices = create_sequences(
        scaled_values,
        LOOK_BACK
    )

    # Split by target date, not window start

    train_mask = indices < train_end

    validation_mask = (
        (indices >= train_end)
        &
        (indices < validation_end)
    )

    test_mask = indices >= validation_end

    datasets = {

        "train": (
            X[train_mask],
            y[train_mask],
            indices[train_mask]
        ),

        "validation": (
            X[validation_mask],
            y[validation_mask],
            indices[validation_mask]
        ),

        "test": (
            X[test_mask],
            y[test_mask],
            indices[test_mask]
        )

    }

    print("\nDataset Shapes")

    for name, (features, targets, _) in (
        datasets.items()
    ):

        print(
            name,
            "X:", features.shape,
            "y:", targets.shape
        )

    return (
        datasets,
        scaler,
        values,
        scaled_values
    )


# 6. Construct LSTM model

def build_model():

    model = Sequential([

        Input(shape=(LOOK_BACK, 1)),

        LSTM(
            64,
            return_sequences=True
        ),

        Dropout(0.2),

        LSTM(32),

        Dense(1)

    ])

    optimizer = tf.keras.optimizers.Adam(
        learning_rate=LEARNING_RATE
    )

    model.compile(

        optimizer=optimizer,

        loss="mean_squared_error",

        metrics=["mae"]

    )

    model.summary()

    with open(

        OUTPUT_DIR / "model_summary.txt",

        "w",

        encoding="utf-8"

    ) as file:

        model.summary(
            print_fn=lambda line: file.write(
                line + "\n"
            )
        )

    return model


# 7. Train model

def train_model(model, datasets):

    X_train, y_train, _ = datasets["train"]

    X_val, y_val, _ = datasets["validation"]

    early_stopping = EarlyStopping(

        monitor="val_loss",

        patience=20,

        restore_best_weights=True

    )

    start_time = time.perf_counter()

    history = model.fit(

        X_train,

        y_train,

        validation_data=(X_val, y_val),

        epochs=EPOCHS,

        batch_size=BATCH_SIZE,

        shuffle=False,

        callbacks=[early_stopping],

        verbose=1

    )

    training_time = (
        time.perf_counter() - start_time
    )

    print(
        "\nTraining Time:",
        f"{training_time:.2f} seconds"
    )

    return history, training_time


# 8. Reverse normalization

def inverse_transform(values, scaler):

    values = np.asarray(values).reshape(-1, 1)

    return scaler.inverse_transform(
        values
    ).ravel()


# 9. Generate predictions

def predict_dataset(model, dataset, scaler):

    X, y, indices = dataset

    scaled_predictions = model.predict(
        X,
        verbose=0
    )

    actual = inverse_transform(y, scaler)

    predicted = inverse_transform(
        scaled_predictions,
        scaler
    )

    return actual, predicted, indices


# 10. Calculate evaluation metrics

def calculate_metrics(actual, predicted):

    mse = mean_squared_error(
        actual,
        predicted
    )

    return {

        "MAE": float(
            mean_absolute_error(
                actual,
                predicted
            )
        ),

        "MSE": float(mse),

        "RMSE": float(np.sqrt(mse)),

        "MAPE_Percent": float(

            mean_absolute_percentage_error(
                actual,
                predicted
            ) * 100

        ),

        "R2_Score": float(
            r2_score(actual, predicted)
        )

    }


# 11. Evaluate baseline forecasts

def compare_baselines(
    actual,
    lstm_predictions,
    indices,
    original_values
):

    original_values = original_values.ravel()

    naive_predictions = (
        original_values[indices - 1]
    )

    seasonal_predictions = (
        original_values[indices - 12]
    )

    models = {

        "LSTM": lstm_predictions,

        "Naive": naive_predictions,

        "Seasonal Naive": seasonal_predictions

    }

    results = []

    for name, predictions in models.items():

        metrics = calculate_metrics(
            actual,
            predictions
        )

        results.append({

            "Model": name,

            **metrics

        })

    comparison = pd.DataFrame(results)

    comparison.to_csv(

        OUTPUT_DIR / "model_comparison.csv",

        index=False

    )

    print("\nModel Comparison")

    print(comparison.to_string(index=False))

    return (
        comparison,
        naive_predictions,
        seasonal_predictions
    )


# 12. Plot training history

def plot_training_history(history):

    history_df = pd.DataFrame(
        history.history
    )

    history_df.insert(

        0,

        "Epoch",

        np.arange(1, len(history_df) + 1)

    )

    history_df.to_csv(

        OUTPUT_DIR / "training_history.csv",

        index=False

    )

    plt.figure(figsize=(10, 5))

    plt.plot(

        history_df["Epoch"],

        history_df["loss"],

        label="Training Loss"

    )

    plt.plot(

        history_df["Epoch"],

        history_df["val_loss"],

        label="Validation Loss"

    )

    plt.xlabel("Epoch")
    plt.ylabel("Mean Squared Error")
    plt.title("LSTM Training and Validation Loss")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(

        OUTPUT_DIR / "training_loss.png",

        dpi=150

    )

    plt.close()


# 13. Plot complete prediction history

def plot_predictions(
    dataframe,
    prediction_results
):

    plt.figure(figsize=(14, 6))

    plt.plot(

        dataframe["Month"],

        dataframe["Passengers"],

        label="Actual Passengers"

    )

    for name, (_, predictions, indices) in (
        prediction_results.items()
    ):

        plt.plot(

            dataframe["Month"].iloc[indices],

            predictions,

            label=f"{name.title()} Predictions"

        )

    plt.axvline(

        dataframe["Month"].iloc[TRAIN_SIZE],

        linestyle="--",

        label="Validation Start"

    )

    plt.axvline(

        dataframe["Month"].iloc[
            TRAIN_SIZE + VALIDATION_SIZE
        ],

        linestyle=":",

        label="Test Start"

    )

    plt.xlabel("Year")
    plt.ylabel("Passengers (Thousands)")
    plt.title("Actual vs LSTM Predicted Passengers")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(

        OUTPUT_DIR / "actual_vs_predicted.png",

        dpi=150

    )

    plt.close()


# 14. Plot test predictions

def plot_test_predictions(test_df):

    plt.figure(figsize=(13, 6))

    for column in [

        "Actual",

        "LSTM",

        "Naive",

        "Seasonal_Naive"

    ]:

        plt.plot(

            test_df["Month"],

            test_df[column],

            marker="o",

            label=column

        )

    plt.xlabel("Month")
    plt.ylabel("Passengers (Thousands)")
    plt.title("Test Set Forecast Comparison")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.xticks(rotation=45)
    plt.tight_layout()

    plt.savefig(

        OUTPUT_DIR / "test_predictions.png",

        dpi=150

    )

    plt.close()


# 15. Plot residual errors

def plot_residuals(test_df):

    residuals = (
        test_df["Actual"] - test_df["LSTM"]
    )

    plt.figure(figsize=(12, 5))

    plt.bar(

        test_df["Month"],

        residuals,

        width=20

    )

    plt.axhline(0, linestyle="--")

    plt.xlabel("Month")
    plt.ylabel("Actual - Predicted")
    plt.title("LSTM Test Prediction Residuals")
    plt.xticks(rotation=45)
    plt.tight_layout()

    plt.savefig(

        OUTPUT_DIR / "prediction_residuals.png",

        dpi=150

    )

    plt.close()


# 16. Plot baseline comparison

def plot_model_comparison(comparison):

    plt.figure(figsize=(8, 5))

    bars = plt.bar(

        comparison["Model"],

        comparison["RMSE"]

    )

    plt.bar_label(bars, fmt="%.2f")

    plt.ylabel("RMSE (Thousands of Passengers)")

    plt.title("Forecasting Model Comparison")

    plt.margins(y=0.2)
    plt.tight_layout()

    plt.savefig(

        OUTPUT_DIR / "rmse_comparison.png",

        dpi=150

    )

    plt.close()


# 17. Forecast future months recursively

def forecast_future(
    model,
    scaled_values,
    scaler,
    dataframe
):

    window = scaled_values[
        -LOOK_BACK:
    ].copy()

    future_scaled = []

    for _ in range(FUTURE_MONTHS):

        model_input = window.reshape(
            1,
            LOOK_BACK,
            1
        )

        prediction = model.predict(

            model_input,

            verbose=0

        )[0, 0]

        future_scaled.append(prediction)

        window = np.vstack([

            window[1:],

            [[prediction]]

        ])

    future_predictions = inverse_transform(

        future_scaled,

        scaler

    )

    future_dates = pd.date_range(

        start=(
            dataframe["Month"].iloc[-1]
            + pd.offsets.MonthBegin(1)
        ),

        periods=FUTURE_MONTHS,

        freq="MS"

    )

    forecast_df = pd.DataFrame({

        "Month": future_dates,

        "Predicted_Passengers": future_predictions

    })

    forecast_df.to_csv(

        OUTPUT_DIR / "future_forecast.csv",

        index=False

    )

    print("\nFuture Passenger Forecast")

    print(forecast_df.to_string(index=False))

    return forecast_df


# 18. Plot future forecast

def plot_future_forecast(
    dataframe,
    forecast_df
):

    plt.figure(figsize=(14, 6))

    plt.plot(

        dataframe["Month"],

        dataframe["Passengers"],

        label="Historical Passengers"

    )

    forecast_dates = pd.concat([

        dataframe["Month"].tail(1),

        forecast_df["Month"]

    ])

    forecast_values = np.concatenate([

        dataframe["Passengers"].tail(1),

        forecast_df["Predicted_Passengers"]

    ])

    plt.plot(

        forecast_dates,

        forecast_values,

        linestyle="--",

        marker="o",

        label="Future LSTM Forecast"

    )

    plt.xlabel("Year")
    plt.ylabel("Passengers (Thousands)")
    plt.title("Airline Passenger Forecast for 1961")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(

        OUTPUT_DIR / "future_forecast.png",

        dpi=150

    )

    plt.close()


# 19. Main program

def main():

    print("=" * 65)

    print("LSTM AIRLINE PASSENGER PREDICTION")

    print("=" * 65)

    print("TensorFlow Version:", tf.__version__)

    print(

        "Available GPUs:",

        len(
            tf.config.list_physical_devices("GPU")
        )

    )

    dataframe = load_dataset()

    plot_original_dataset(dataframe)

    (
        datasets,
        scaler,
        original_values,
        scaled_values
    ) = prepare_data(dataframe)

    model = build_model()

    history, training_time = train_model(

        model,

        datasets

    )

    plot_training_history(history)

    prediction_results = {}

    evaluation_results = {}

    # Evaluate each chronological split

    for name, dataset in datasets.items():

        actual, predicted, indices = (
            predict_dataset(
                model,
                dataset,
                scaler
            )
        )

        prediction_results[name] = (

            actual,

            predicted,

            indices

        )

        evaluation_results[name] = (
            calculate_metrics(
                actual,
                predicted
            )
        )

        print(f"\n{name.title()} Metrics")

        for metric, value in (
            evaluation_results[name].items()
        ):

            print(f"{metric}: {value:.4f}")

    # Evaluate test predictions

    test_actual, test_predicted, test_indices = (
        prediction_results["test"]
    )

    (
        comparison,
        naive_predictions,
        seasonal_predictions
    ) = compare_baselines(

        test_actual,

        test_predicted,

        test_indices,

        original_values

    )

    test_df = pd.DataFrame({

        "Month": dataframe["Month"]
        .iloc[test_indices].to_numpy(),

        "Actual": test_actual,

        "LSTM": test_predicted,

        "Naive": naive_predictions,

        "Seasonal_Naive": seasonal_predictions,

        "Residual": (
            test_actual - test_predicted
        )

    })

    test_df.to_csv(

        OUTPUT_DIR / "test_predictions.csv",

        index=False

    )

    print("\nTest Prediction Samples")

    print(test_df.head(10).to_string(index=False))

    # Generate evaluation plots

    plot_predictions(

        dataframe,

        prediction_results

    )

    plot_test_predictions(test_df)

    plot_residuals(test_df)

    plot_model_comparison(comparison)

    # Forecast January to December 1961

    forecast_df = forecast_future(

        model,

        scaled_values,

        scaler,

        dataframe

    )

    plot_future_forecast(

        dataframe,

        forecast_df

    )

    # Save trained model

    model.save(

        OUTPUT_DIR / "airline_lstm.keras"

    )

    # Save normalization parameters

    scaler_parameters = {

        "data_min": scaler.data_min_.tolist(),

        "data_max": scaler.data_max_.tolist(),

        "scale": scaler.scale_.tolist(),

        "min": scaler.min_.tolist(),

        "feature_range": list(
            scaler.feature_range
        )

    }

    with open(

        OUTPUT_DIR / "scaler_parameters.json",

        "w",

        encoding="utf-8"

    ) as file:

        json.dump(
            scaler_parameters,
            file,
            indent=4
        )

    # Save experiment summary

    summary = {

        "dataset": "International Airline Passengers",

        "observations": len(dataframe),

        "look_back": LOOK_BACK,

        "model_parameters": model.count_params(),

        "epochs_completed": len(
            history.history["loss"]
        ),

        "best_validation_epoch": int(
            np.argmin(history.history["val_loss"])
        ) + 1,

        "training_time_seconds": training_time,

        "training_sequences": len(
            datasets["train"][0]
        ),

        "validation_sequences": len(
            datasets["validation"][0]
        ),

        "test_sequences": len(
            datasets["test"][0]
        ),

        "evaluation": evaluation_results,

        "future_forecast_months": FUTURE_MONTHS

    }

    with open(

        OUTPUT_DIR / "experiment_summary.json",

        "w",

        encoding="utf-8"

    ) as file:

        json.dump(summary, file, indent=4)

    print("\n" + "=" * 65)

    print("EXPERIMENT COMPLETED")

    print("=" * 65)

    print(

        "Test RMSE:",

        f"{evaluation_results['test']['RMSE']:.4f}"

    )

    print(

        "Test MAE:",

        f"{evaluation_results['test']['MAE']:.4f}"

    )

    print(

        "Test MAPE:",

        f"{evaluation_results['test']['MAPE_Percent']:.2f}%"

    )

    print("Results saved in:", OUTPUT_DIR)


if __name__ == "__main__":

    main()
