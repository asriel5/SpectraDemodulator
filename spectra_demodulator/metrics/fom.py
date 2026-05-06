import numpy as np


def fwhm_from_spectrum(x, y):
    """
    Estimate FWHM for a spectrum.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.shape != y.shape:
        raise ValueError("x and y must have the same shape.")

    peak_idx = np.argmax(y)
    half_max = y[peak_idx] / 2.0

    left_idx = np.where(y[:peak_idx] <= half_max)[0]
    right_idx = np.where(y[peak_idx:] <= half_max)[0]

    if left_idx.size == 0 or right_idx.size == 0:
        return np.nan

    left = left_idx[-1]
    right = peak_idx + right_idx[0]
    return float(x[right] - x[left])


def compute_fom(sensitivity, fwhm):
    """
    FOM = sensitivity / FWHM.
    """
    if fwhm == 0:
        return np.inf
    return float(sensitivity) / float(fwhm)
