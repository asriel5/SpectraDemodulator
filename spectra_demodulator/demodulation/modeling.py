import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.svm import SVR


def _metrics(labels, predictions):
    return {
        "r2": r2_score(labels, predictions),
        "mse": mean_squared_error(labels, predictions),
        "variance": np.var(predictions),
    }


def fit_regression_model(features, labels, model_type="linear", params=None):
    """
    Fit a regression model for feature-label mapping.
    """
    if params is None:
        params = {}

    model_type = model_type.lower()
    if model_type == "linear":
        model = LinearRegression(**params)
    elif model_type == "svr":
        model = SVR(**params)
    elif model_type == "rf":
        model = RandomForestRegressor(**params)
    elif model_type == "gpr":
        model = GaussianProcessRegressor(**params)
    else:
        raise ValueError(f"Unsupported model_type: {model_type}")

    model.fit(features, labels)
    predictions = model.predict(features)
    return model, predictions, _metrics(labels, predictions)


def evaluate_regression_model(model, features, labels):
    """
    Evaluate a trained model.
    """
    predictions = model.predict(features)
    return predictions, _metrics(labels, predictions)
