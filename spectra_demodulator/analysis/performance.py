import numpy as np

from ..metrics.fom import compute_fom, fwhm_from_spectrum
from ..metrics.sensitivity import compute_sensitivity
from ..metrics.stability import compute_drift, compute_noise_std, compute_repeatability


def analyze_performance(spectra, labels, feature=None, wavelength=None):
    """
    Compute core sensor performance metrics.
    """
    spectra = np.asarray(spectra, dtype=float)
    labels = np.asarray(labels, dtype=float)

    results = {}

    if feature is not None:
        sens = compute_sensitivity(labels, feature)
        results["sensitivity"] = sens
    else:
        results["sensitivity"] = None

    # FWHM and FOM use the mean spectrum as default
    mean_spectrum = np.mean(spectra, axis=0)
    if wavelength is None:
        wavelength = np.arange(mean_spectrum.size)
    fwhm = fwhm_from_spectrum(wavelength, mean_spectrum)
    results["fwhm"] = fwhm
    if results["sensitivity"] is not None:
        results["fom"] = compute_fom(results["sensitivity"]["sensitivity"], fwhm)
    else:
        results["fom"] = None

    results["repeatability"] = compute_repeatability(labels)
    results["drift"] = compute_drift(labels)
    results["noise_std"] = compute_noise_std(spectra)

    return results
