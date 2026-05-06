import numpy as np
from scipy.signal import argrelextrema


def detect_peaks(spectra, order=None, order_max=70, order_min=60):
    """
    Detect local maxima and minima for each spectrum.

    :param spectra: 2D numpy array of spectra.
    :param order: optional, if provided it overrides order_max/order_min.
    :param order_max: window size for maxima detection.
    :param order_min: window size for minima detection.
    :return: lists of maxima indices/values and minima indices/values.
    """
    if order is not None:
        order_max = order
        order_min = order

    all_maxima_indices, all_maxima_values = [], []
    all_minima_indices, all_minima_values = [], []

    for spectrum in spectra:
        spectrum = np.asarray(spectrum)
        maxima_indices = argrelextrema(spectrum, np.greater, order=order_max)[0]
        maxima_values = spectrum[maxima_indices]

        minima_indices = argrelextrema(spectrum, np.less, order=order_min)[0]
        minima_values = spectrum[minima_indices]

        all_maxima_indices.append(maxima_indices)
        all_maxima_values.append(maxima_values)
        all_minima_indices.append(minima_indices)
        all_minima_values.append(minima_values)

    return all_maxima_indices, all_maxima_values, all_minima_indices, all_minima_values
