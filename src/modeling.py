
import numpy as np
import pandas as pd

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    mean_absolute_percentage_error,
    r2_score
)

from .features import FEATURES


def train_and_evaluate(df: pd.DataFrame) -> dict:

    # Only use rows with valid features and next-day targets
    data = df.dropna(
        subset=FEATURES + ["Target"]
    ).copy()

    X = data[FEATURES]
    y = data["Target"]

    split = int(len(data) * 0.8)

    if split < 50 or len(data) - split < 20:
        raise ValueError(
            "Not enough observations for training and testing."
        )

    # Chronological split: no random shuffling
    X_train = X.iloc[:split]
    X_test = X.iloc[split:]

    y_train = y.iloc[:split]
    y_test = y.iloc[split:]

    models = {
        "Linear Regression": LinearRegression(),

        "Random Forest": RandomForestRegressor(
            n_estimators=250,
            max_depth=12,
            min_samples_leaf=3,
            random_state=42,
            n_jobs=-1
        )
    }

    results = {}
    predictions = {}

    for name, model in models.items():

        model.fit(X_train, y_train)

        pred = model.predict(X_test)

        results[name] = {
            "model": model,
            "metrics": {
                "MAE": float(
                    mean_absolute_error(y_test, pred)
                ),
                "RMSE": float(
                    np.sqrt(mean_squared_error(y_test, pred))
                ),
                "MAPE": float(
                    mean_absolute_percentage_error(
                        y_test, pred
                    ) * 100
                ),
                "R2": float(
                    r2_score(y_test, pred)
                )
            }
        }

        predictions[name] = pred

    # Use the actual target dates for chart alignment
    test = pd.DataFrame({
        "Date": data["Target_Date"].iloc[split:].to_numpy(),
        "Actual": y_test.to_numpy()
    })

    for name, pred in predictions.items():
        test[name] = pred

    return {
        "models": results,
        "test_predictions": test,
        "split_index": split
    }


def predict_next_day(model, featured: pd.DataFrame) -> float:

    # Latest row has features even though its Target is unavailable
    latest = featured.dropna(
        subset=FEATURES
    ).tail(1)

    if latest.empty:
        raise ValueError("No valid features available for prediction.")

    return float(
        model.predict(latest[FEATURES])[0]
    )
