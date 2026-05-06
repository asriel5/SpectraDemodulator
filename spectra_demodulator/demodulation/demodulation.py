from typing import Optional

import numpy as np

from .traditional_feature_extraction import area_method
from .traditional_feature_extraction import cmd_method
from .traditional_feature_extraction import corelation_method
from .traditional_feature_extraction import correlation_method
from .traditional_feature_extraction import extract_traditional_features


def extract_features(data: np.ndarray, method: str = "correlation", params: Optional[dict] = None) -> np.ndarray:
    """
    Extract features from spectra using the chosen method.
    """
    if params is None:
        params = {}

    method = method.lower()

    if method == "area":
        degree = params.get("degree", 2)
        features = area_method(data, degree=degree)
    elif method == "cmd":
        smooth_width = params.get("smooth_width", 10)
        features = cmd_method(data, smooth_width=smooth_width)
    elif method in ("corelation", "correlation"):
        base_spectrum = params.get("base_spectrum", data[0])
        if method == "corelation":
            features = corelation_method(data, base_spectrum=base_spectrum)
        else:
            features = correlation_method(data, base_spectrum=base_spectrum)
    elif method == "traditional":
        configs = params.get("configs")
        wavelength = params.get("wavelength", None)
        if not configs:
            raise ValueError("traditional feature extraction requires params['configs'].")
        features, _, _ = extract_traditional_features(data, configs=configs, wavelength=wavelength)
    else:
        raise ValueError(f"Unknown method '{method}' for feature extraction.")

    return features
