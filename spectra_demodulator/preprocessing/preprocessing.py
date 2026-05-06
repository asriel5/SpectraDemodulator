from typing import Optional

import numpy as np

from .peak_detection import detect_peaks
from .smoothing import smooth_spectra
from .cropping import crop_spectra
from .fourier_filter import fourier_filter_spectra
from .Savitzk_Golay import savitzky_golay_filter
from .baseline_correction import subtract_baseline
from .cleaning import clean_spectra
from .normalization import normalize_spectra


def preprocess_spectra(data: np.ndarray, method: str = "detect_peaks", params: Optional[dict] = None) -> np.ndarray:
    """
    Preprocess spectra data based on the chosen method.
    """
    if params is None:
        params = {}

    method = method.lower()

    if method == "detect_peaks":
        order = params.get("order", None)
        order_max = params.get("order_max", 70)
        order_min = params.get("order_min", 60)
        processed_data = detect_peaks(data, order=order, order_max=order_max, order_min=order_min)
    elif method == "smooth":
        window_size = params.get("window_size", params.get("smooth_width", 10))
        processed_data = smooth_spectra(data, window_size=window_size)
    elif method == "crop":
        start_idx = params.get("start_idx", 0)
        end_idx = params.get("end_idx", data.shape[1])
        processed_data = crop_spectra(data, start_idx=start_idx, end_idx=end_idx)
    elif method == "fourier":
        freq_start = params.get("freq_start", 0.1)
        freq_end = params.get("freq_end", 0.5)
        processed_data = fourier_filter_spectra(data, freq_start=freq_start, freq_end=freq_end)
    elif method == "savitzky_golay":
        window_length = params.get("window_length", 11)
        polyorder = params.get("polyorder", 3)
        processed_data = savitzky_golay_filter(data, window_length=window_length, polyorder=polyorder)
    elif method == "baseline":
        baseline_method = params.get("baseline_method", "poly")
        degree = params.get("degree", 2)
        percentile = params.get("percentile", 5)
        window_size = params.get("window_size", 101)
        processed_data = subtract_baseline(
            data,
            method=baseline_method,
            degree=degree,
            percentile=percentile,
            window_size=window_size,
        )
    elif method == "normalize":
        norm_method = params.get("norm_method", "minmax")
        processed_data = normalize_spectra(data, method=norm_method)
    elif method == "clean":
        nan_value = params.get("nan_value", 0.0)
        clip = params.get("clip", None)
        processed_data = clean_spectra(data, nan_value=nan_value, clip=clip)
    else:
        raise ValueError(f"Unknown method '{method}' for preprocessing.")

    return processed_data
