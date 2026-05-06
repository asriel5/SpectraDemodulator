import numpy as np


def smooth_spectra(spectra, window_size, mode="same"):
    """
    Smooth spectra using a moving average.

    :param spectra: 2D numpy array of spectra.
    :param window_size: window length for smoothing.
    :param mode: convolution mode, default keeps the same length.
    :return: smoothed spectra.
    """
    if window_size <= 0:
        raise ValueError("window_size must be positive.")

    kernel = np.ones(int(window_size), dtype=float) / float(window_size)
    smoothed_spectra = []

    for spectrum in spectra:
        spectrum = np.asarray(spectrum, dtype=float)
        if spectrum.size < window_size:
            raise ValueError("window_size must be <= spectrum length.")
        smoothed = np.convolve(spectrum, kernel, mode=mode)
        smoothed_spectra.append(smoothed)

    return np.array(smoothed_spectra)
