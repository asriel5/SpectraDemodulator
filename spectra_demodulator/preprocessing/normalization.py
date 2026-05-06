import numpy as np


def normalize_spectra(spectra, method="minmax", eps=1e-12):
    """
    Normalize spectra.

    method:
    - "minmax": scale to [0, 1]
    - "zscore": zero mean, unit variance
    - "max": divide by max
    - "area": divide by sum
    """
    spectra = np.asarray(spectra, dtype=float)
    normalized = []

    for spectrum in spectra:
        if method == "minmax":
            s_min = np.min(spectrum)
            s_max = np.max(spectrum)
            denom = (s_max - s_min) if (s_max - s_min) > eps else eps
            out = (spectrum - s_min) / denom
        elif method == "zscore":
            mean = np.mean(spectrum)
            std = np.std(spectrum)
            denom = std if std > eps else eps
            out = (spectrum - mean) / denom
        elif method == "max":
            s_max = np.max(np.abs(spectrum))
            denom = s_max if s_max > eps else eps
            out = spectrum / denom
        elif method == "area":
            area = np.sum(np.abs(spectrum))
            denom = area if area > eps else eps
            out = spectrum / denom
        else:
            raise ValueError(f"Unsupported normalization method: {method}")

        normalized.append(out)

    return np.array(normalized)
