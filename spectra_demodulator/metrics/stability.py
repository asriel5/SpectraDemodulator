import numpy as np


def compute_repeatability(values):
    """
    Repeatability as standard deviation.
    """
    values = np.asarray(values, dtype=float)
    return float(np.std(values))


def compute_drift(values):
    """
    Drift estimated as slope over index.
    """
    values = np.asarray(values, dtype=float)
    x = np.arange(values.size, dtype=float)
    slope, intercept = np.polyfit(x, values, 1)
    return {"drift_slope": float(slope), "intercept": float(intercept)}


def compute_noise_std(spectra):
    """
    Noise level estimated as per-spectrum std, then averaged.
    """
    spectra = np.asarray(spectra, dtype=float)
    return float(np.mean(np.std(spectra, axis=1)))
