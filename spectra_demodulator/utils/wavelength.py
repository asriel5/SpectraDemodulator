import numpy as np


def map_indices_to_wavelength(indices, wavelength):
    """
    Map index or indices to wavelength values.
    """
    wavelength = np.asarray(wavelength)
    if wavelength.size == 0:
        raise ValueError("Wavelength array is empty.")
    return wavelength[np.asarray(indices, dtype=int)]
