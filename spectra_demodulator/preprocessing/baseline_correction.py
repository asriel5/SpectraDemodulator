import numpy as np

from .smoothing import smooth_spectra


def _poly_baseline(x, y, degree):
    coeffs = np.polyfit(x, y, degree)
    return np.polyval(coeffs, x)


def subtract_baseline(spectra, method="poly", degree=2, percentile=5, window_size=101):
    """
    Subtract baseline from spectra.

    method:
    - "poly": polynomial fit on each spectrum.
    - "percentile": subtract percentile value.
    - "min": subtract min value.
    - "moving_average": subtract a smoothed baseline.
    """
    spectra = np.asarray(spectra, dtype=float)
    baselined = []

    for spectrum in spectra:
        x = np.arange(spectrum.size)
        if method == "poly":
            baseline = _poly_baseline(x, spectrum, degree)
        elif method == "percentile":
            baseline = np.percentile(spectrum, percentile)
        elif method == "min":
            baseline = np.min(spectrum)
        elif method == "moving_average":
            baseline = smooth_spectra(spectra=np.array([spectrum]), window_size=window_size)[0]
        else:
            raise ValueError(f"Unsupported baseline method: {method}")

        baselined.append(spectrum - baseline)

    return np.array(baselined)
