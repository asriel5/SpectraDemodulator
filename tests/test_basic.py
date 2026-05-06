import numpy as np

from spectra_demodulator.demodulation.ri_demodulation import evaluate_model, polynomial_regression
from spectra_demodulator.preprocessing.fourier_filter import fourier_filter_spectra
from spectra_demodulator.preprocessing.peak_detection import detect_peaks
from spectra_demodulator.preprocessing.smoothing import smooth_spectra


def test_detect_peaks_order():
    spectra = np.array([[0, 1, 0, 1, 0]], dtype=float)
    maxima_indices, maxima_values, minima_indices, minima_values = detect_peaks(spectra, order=1)

    assert maxima_indices[0].tolist() == [1, 3]
    assert minima_indices[0].tolist() == [2]
    assert maxima_values[0].tolist() == [1.0, 1.0]
    assert minima_values[0].tolist() == [0.0]


def test_smoothing_keeps_length():
    spectra = np.array([[1, 2, 3, 4, 5]], dtype=float)
    smoothed = smooth_spectra(spectra, window_size=3)
    assert smoothed.shape == spectra.shape


def test_fourier_filter_shape():
    spectra = np.random.randn(2, 128)
    filtered = fourier_filter_spectra(spectra, freq_start=0.1, freq_end=0.4)
    assert filtered.shape == spectra.shape


def test_polynomial_regression_eval():
    x = np.linspace(0, 1, 20)
    features = x.reshape(-1, 1)
    labels = 2 * x + 1
    model, preds, _ = polynomial_regression(features, labels, degree=2)
    eval_preds, _ = evaluate_model(model, features, labels)
    assert preds.shape == labels.shape
    assert np.allclose(preds, eval_preds)
