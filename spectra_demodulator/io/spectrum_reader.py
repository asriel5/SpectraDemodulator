from pathlib import Path

import numpy as np
import pandas as pd


def _read_table(path, dtype="float32", skip_rows=0, comment=None):
    return pd.read_csv(
        path,
        header=None,
        sep=None,
        engine="python",
        dtype=dtype,
        skiprows=skip_rows,
        comment=comment,
    ).to_numpy()


def read_single_spectrum_file(
    path,
    intensity_column=None,
    return_wavelength=False,
    dtype="float32",
    skip_rows=0,
    comment=None,
):
    """
    Read a single spectrum from a text/csv file.

    Supports:
    - 1 column: treated as intensity.
    - 2+ columns: intensity_column selects intensity (default: last column).
    """
    arr = _read_table(path, dtype=dtype, skip_rows=skip_rows, comment=comment)
    if arr.ndim != 2:
        raise ValueError("Input file must be a 2D table.")

    if arr.shape[1] == 1:
        intensity = arr[:, 0]
        wavelength = None
    else:
        if intensity_column is None:
            intensity_column = arr.shape[1] - 1
        intensity = arr[:, intensity_column]
        wavelength = arr[:, 0] if return_wavelength else None

    if return_wavelength:
        return wavelength, intensity
    return intensity


def read_spectra_file(
    path,
    mode="auto",
    dtype="float32",
    intensity_column=None,
    wavelength_column=None,
    return_wavelength=False,
    wavelength_file=None,
    skip_rows=0,
    comment=None,
):
    """
    Read spectra from a file and return a 2D numpy array (n_samples, n_points).

    mode:
    - "auto": try to infer (default).
    - "row_spectra": each row is a spectrum.
    - "col_spectra": each column is a spectrum.
    - "single": single spectrum file.

    wavelength_column: optional index for wavelength column to drop.
    """
    arr = _read_table(path, dtype=dtype, skip_rows=skip_rows, comment=comment)

    if mode == "single":
        spectrum = read_single_spectrum_file(
            path,
            intensity_column=intensity_column,
            return_wavelength=return_wavelength,
            dtype=dtype,
            skip_rows=skip_rows,
            comment=comment,
        )
        if return_wavelength:
            wavelength, intensity = spectrum
            return intensity.reshape(1, -1), wavelength
        return spectrum.reshape(1, -1)

    wavelength = None
    if wavelength_file is not None:
        wavelength = _read_table(wavelength_file, dtype=dtype, skip_rows=skip_rows, comment=comment).reshape(-1)
    elif wavelength_column is not None and arr.shape[1] > 1:
        wavelength = arr[:, wavelength_column].copy()
        arr = np.delete(arr, wavelength_column, axis=1)

    if mode == "row_spectra":
        return (arr, wavelength) if return_wavelength else arr
    if mode == "col_spectra":
        return (arr.T, wavelength) if return_wavelength else arr.T

    # auto
    if arr.shape[0] == 1:
        return (arr, wavelength) if return_wavelength else arr
    if arr.shape[1] == 1:
        return (arr, wavelength) if return_wavelength else arr
    # heuristic: if rows >> cols, assume row_spectra
    if arr.shape[0] >= arr.shape[1]:
        return (arr, wavelength) if return_wavelength else arr
    return (arr.T, wavelength) if return_wavelength else arr.T
