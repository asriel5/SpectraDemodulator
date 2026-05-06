import numpy as np


def compute_sensitivity(labels, feature, method="linear"):
    """
    Compute sensitivity as slope of feature vs label.
    """
    labels = np.asarray(labels, dtype=float)
    feature = np.asarray(feature, dtype=float)

    if method == "linear":
        slope, intercept = np.polyfit(labels, feature, 1)
        return {"sensitivity": slope, "intercept": intercept}

    raise ValueError(f"Unsupported sensitivity method: {method}")
