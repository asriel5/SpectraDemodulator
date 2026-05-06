import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures


def _metrics(labels, predictions):
    return {
        "r2": r2_score(labels, predictions),
        "mse": mean_squared_error(labels, predictions),
        "variance": np.var(predictions),
    }


def _drop_nan(features, labels):
    features = np.asarray(features, dtype=float)
    labels = np.asarray(labels, dtype=float)
    mask = np.all(np.isfinite(features), axis=1) & np.isfinite(labels)
    return features[mask], labels[mask], mask


def linear_regression(features, labels, drop_nan=True):
    """
    Fit linear regression on spectral features.
    """
    if drop_nan:
        features, labels, _ = _drop_nan(features, labels)
    model = LinearRegression()
    model.fit(features, labels)
    predictions = model.predict(features)
    return model, predictions, _metrics(labels, predictions)


def polynomial_regression(features, labels, degree=2, drop_nan=True):
    """
    Fit polynomial regression using a Pipeline (PolynomialFeatures + LinearRegression).
    """
    if drop_nan:
        features, labels, _ = _drop_nan(features, labels)
    model = Pipeline(
        steps=[
            ("poly", PolynomialFeatures(degree=degree, include_bias=False)),
            ("linear", LinearRegression()),
        ]
    )
    model.fit(features, labels)
    predictions = model.predict(features)
    return model, predictions, _metrics(labels, predictions)


def evaluate_model(model, features, labels, drop_nan=True):
    """
    Evaluate a trained model on features.
    """
    if drop_nan:
        features, labels, _ = _drop_nan(features, labels)
    predictions = model.predict(features)
    return predictions, _metrics(labels, predictions)


def map_features_to_labels(features, labels, method="linear", degree=2, drop_nan=True):
    """
    Unified feature-to-label mapping.
    """
    method = method.lower()
    if method == "linear":
        return linear_regression(features, labels, drop_nan=drop_nan)
    if method == "polynomial":
        return polynomial_regression(features, labels, degree=degree, drop_nan=drop_nan)
    raise ValueError(f"Unsupported method: {method}")
