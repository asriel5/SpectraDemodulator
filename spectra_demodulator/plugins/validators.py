from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np


def ensure_2d(array: Any) -> np.ndarray:
    arr = np.asarray(array)
    if arr.ndim == 1:
        return arr.reshape(-1, 1)
    return arr


def ensure_1d(array: Any) -> np.ndarray:
    arr = np.asarray(array)
    if arr.ndim > 1:
        return arr.reshape(-1)
    return arr


def check_nan_inf(array: Any) -> Dict[str, int]:
    arr = np.asarray(array)
    nan_count = int(np.sum(np.isnan(arr)))
    inf_count = int(np.sum(~np.isfinite(arr))) - nan_count
    return {"nan": nan_count, "inf": inf_count}


def auto_cast_float(array: Any) -> np.ndarray:
    arr = np.asarray(array)
    if arr.dtype.kind in {"i", "u", "f"}:
        return arr.astype("float64", copy=False)
    return arr.astype("float64")


def validate_shapes(spectra: Any, labels: Any) -> Tuple[bool, str]:
    x = ensure_2d(spectra)
    y = ensure_1d(labels)
    if x.shape[0] != y.shape[0]:
        return False, f"sample count mismatch: spectra={x.shape[0]} labels={y.shape[0]}"
    return True, "ok"


def validate_wavelength(wavelength: Any, spectra: Any) -> Tuple[bool, str]:
    if wavelength is None:
        return True, "no wavelength provided"
    wl = ensure_1d(wavelength)
    x = ensure_2d(spectra)
    if wl.shape[0] != x.shape[1]:
        return False, f"wavelength length mismatch: wl={wl.shape[0]} spectra_cols={x.shape[1]}"
    return True, "ok"


def summarize_array(array: Any) -> Dict[str, Any]:
    arr = np.asarray(array)
    if arr.size == 0:
        return {"shape": arr.shape, "dtype": str(arr.dtype), "min": None, "max": None, "mean": None}
    return {
        "shape": arr.shape,
        "dtype": str(arr.dtype),
        "min": float(np.nanmin(arr)),
        "max": float(np.nanmax(arr)),
        "mean": float(np.nanmean(arr)),
    }


def validate_inputs(spectra: Any, labels: Any, wavelength: Any = None) -> Dict[str, Any]:
    ok_shapes, msg_shapes = validate_shapes(spectra, labels)
    ok_wl, msg_wl = validate_wavelength(wavelength, spectra)
    stats = {
        "shapes": msg_shapes,
        "wavelength": msg_wl,
        "spectra_summary": summarize_array(spectra),
        "labels_summary": summarize_array(labels),
        "spectra_nan_inf": check_nan_inf(spectra),
        "labels_nan_inf": check_nan_inf(labels),
    }
    return {"ok": bool(ok_shapes and ok_wl), "stats": stats}


def check_monotonic(array: Any, strict: bool = False) -> bool:
    arr = ensure_1d(array)
    if arr.size < 2:
        return True
    diffs = np.diff(arr)
    if strict:
        return bool(np.all(diffs > 0) or np.all(diffs < 0))
    return bool(np.all(diffs >= 0) or np.all(diffs <= 0))


def safe_slice(array: Any, start: int, end: int) -> np.ndarray:
    arr = np.asarray(array)
    n = arr.shape[0]
    s = max(0, min(start, n))
    e = max(0, min(end, n))
    return arr[s:e]


def enforce_finite(array: Any, fill_value: float = 0.0) -> np.ndarray:
    arr = auto_cast_float(array)
    mask = ~np.isfinite(arr)
    if np.any(mask):
        arr = arr.copy()
        arr[mask] = fill_value
    return arr

