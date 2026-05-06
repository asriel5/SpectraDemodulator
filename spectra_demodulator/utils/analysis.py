import numpy as np

from ..demodulation.ri_demodulation import evaluate_model
from ..demodulation.ri_demodulation import linear_regression
from ..demodulation.ri_demodulation import polynomial_regression


def cross_validation(train_features, train_labels, test_features, test_labels, model_type="linear", degree=2):
    """
    Train on train_features and evaluate on test_features.
    """
    if model_type == "linear":
        model, train_predictions, train_metrics = linear_regression(train_features, train_labels)
    elif model_type == "polynomial":
        model, train_predictions, train_metrics = polynomial_regression(train_features, train_labels, degree)
    else:
        raise ValueError("Unsupported model type. Use 'linear' or 'polynomial'.")

    test_predictions, test_metrics = evaluate_model(model, test_features, test_labels)

    return {
        "train_metrics": train_metrics,
        "test_metrics": test_metrics,
        "train_predictions": train_predictions,
        "test_predictions": test_predictions,
    }


def k_fold_cross_validation(features, labels, k=5, model_type="linear", degree=2):
    """
    K-fold cross validation for regression models.
    """
    if k <= 1:
        raise ValueError("k must be greater than 1.")

    fold_size = len(features) // k
    metrics_list = []

    for i in range(k):
        start = i * fold_size
        end = start + fold_size

        test_features = features[start:end]
        test_labels = labels[start:end]
        train_features = np.concatenate((features[:start], features[end:]), axis=0)
        train_labels = np.concatenate((labels[:start], labels[end:]), axis=0)

        metrics = cross_validation(train_features, train_labels, test_features, test_labels, model_type, degree)
        metrics_list.append(metrics)

    return metrics_list
