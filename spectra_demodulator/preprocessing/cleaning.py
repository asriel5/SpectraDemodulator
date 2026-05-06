import numpy as np


def clean_spectra(spectra, nan_value=0.0, clip=None):
    """
    Basic cleaning:
    - Replace NaN/Inf with nan_value
    - Optional clipping: clip=(min, max)
    """
    spectra = np.asarray(spectra, dtype=float)
    cleaned = np.nan_to_num(spectra, nan=nan_value, posinf=nan_value, neginf=nan_value)

    if clip is not None:
        cleaned = np.clip(cleaned, clip[0], clip[1])

    return cleaned
