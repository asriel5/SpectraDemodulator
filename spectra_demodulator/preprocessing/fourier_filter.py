import numpy as np


def _freq_to_index(value, n):
    if isinstance(value, float) and 0.0 < value <= 1.0:
        return int(value * (n // 2))
    return int(value)


def fourier_filter_spectra(spectra, freq_start=0.1, freq_end=0.5):
    """
    Band-pass filter spectra using real FFT.

    :param spectra: 2D numpy array of spectra.
    :param freq_start: low cutoff; float in (0, 1] as fraction of Nyquist or int index.
    :param freq_end: high cutoff; float in (0, 1] as fraction of Nyquist or int index.
    :return: filtered spectra.
    """
    filtered_spectra = []

    for spectrum in spectra:
        spectrum = np.asarray(spectrum, dtype=float)
        n = spectrum.size
        low = _freq_to_index(freq_start, n)
        high = _freq_to_index(freq_end, n)

        low = max(low, 0)
        high = min(high, n // 2 + 1)
        if high <= low:
            raise ValueError("freq_end must be greater than freq_start.")

        spectrum_fft = np.fft.rfft(spectrum)
        spectrum_fft[:low] = 0
        spectrum_fft[high:] = 0
        filtered_spectrum = np.fft.irfft(spectrum_fft, n=n)
        filtered_spectra.append(filtered_spectrum)

    return np.array(filtered_spectra)


def fourier_filter(spectra, low_freq_cutoff, high_freq_cutoff):
    """
    Backward-compatible wrapper with original parameter names.
    """
    return fourier_filter_spectra(spectra, freq_start=low_freq_cutoff, freq_end=high_freq_cutoff)
