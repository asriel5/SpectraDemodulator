import numpy as np
from scipy.signal import savgol_filter


def _sanitize_window_length(window_length, n):
    window_length = int(window_length)
    if window_length % 2 == 0:
        window_length += 1
    if window_length > n:
        window_length = n if n % 2 == 1 else n - 1
    if window_length < 3:
        raise ValueError("window_length must be at least 3 and <= spectrum length.")
    return window_length


def savitzky_golay_filter(spectra, window_length=4500, polyorder=2):
    """
    Smooth spectra using Savitzky-Golay filter.

    :param spectra: 2D numpy array of spectra.
    :param window_length: filter window length (odd).
    :param polyorder: polynomial order.
    :return: smoothed spectra.
    """
    smoothed_spectra = []

    for spectrum in spectra:
        spectrum = np.asarray(spectrum, dtype=float)
        wl = _sanitize_window_length(window_length, spectrum.size)
        if polyorder >= wl:
            raise ValueError("polyorder must be less than window_length.")
        smoothed_spectrum = savgol_filter(spectrum, wl, polyorder)
        smoothed_spectra.append(smoothed_spectrum)

    return np.array(smoothed_spectra)
