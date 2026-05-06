import numpy as np
from scipy.integrate import quad
from scipy.optimize import fsolve
from scipy.signal import find_peaks

from ..preprocessing.peak_detection import detect_peaks
from ..preprocessing.smoothing import smooth_spectra


def area_method(spectra, degree=2):
    """
    Fit upper/lower envelopes and compute the area between them.
    """
    areas = []

    for spectrum in spectra:
        maxima_indices, maxima_values, minima_indices, minima_values = detect_peaks(np.array([spectrum]))

        x_upper = maxima_indices[0]
        x_lower = minima_indices[0]
        upper_envelope_data = maxima_values[0]
        lower_envelope_data = minima_values[0]

        if len(x_upper) <= degree or len(x_lower) <= degree:
            areas.append(np.nan)
            continue

        p_upper = np.polyfit(x_upper, upper_envelope_data, degree)
        p_lower = np.polyfit(x_lower, lower_envelope_data, degree)

        upper_envelope_poly = np.poly1d(p_upper)
        lower_envelope_poly = np.poly1d(p_lower)

        def integrand(x):
            return upper_envelope_poly(x) - lower_envelope_poly(x)

        start_index = int(min(x_upper[0], x_lower[0]))
        end_index = int(max(x_upper[-1], x_lower[-1]))
        area, _ = quad(integrand, start_index, end_index)
        areas.append(area)

    return np.array(areas)


def cmd_method(spectra, smooth_width=10):
    """
    Calculate CMD (Cumulative Mean Deviation).
    """
    cmd_values = []

    for spectrum in spectra:
        spectrum_smooth = smooth_spectra(np.array([spectrum]), smooth_width)[0]
        spectrum_ave_filtered = np.mean(spectrum_smooth)

        cmd = np.cumsum(np.abs(spectrum - spectrum_ave_filtered)) / (np.arange(len(spectrum)) + 1)
        max_val = np.max(cmd)
        if max_val > 0:
            cmd = cmd / max_val
        cmd_values.append(cmd)

    return np.array(cmd_values)


def corelation_method(spectra, base_spectrum):
    """
    Compute max cross-correlation to the base spectrum.
    """
    cross_correlations = []

    for spectrum in spectra:
        if len(spectrum) != len(base_spectrum):
            raise ValueError("Base spectrum length must match input spectrum length.")

        correlation = np.correlate(spectrum, base_spectrum, mode="full")
        max_correlation = np.max(correlation)
        cross_correlations.append(max_correlation)

    return np.array(cross_correlations)


def correlation_method(spectra, base_spectrum):
    """
    Alias for corelation_method.
    """
    return corelation_method(spectra, base_spectrum)


def cross_section_method(spectra, degree1=5, degree2=6, initial_guess=6000):
    """
    Find intersections between polynomial-fitted upper/lower envelopes.
    """
    intersections = []

    for spectrum in spectra:
        maxima_indices, maxima_values, minima_indices, minima_values = detect_peaks(np.array([spectrum]))

        x_upper = maxima_indices[0]
        x_lower = minima_indices[0]
        if len(x_upper) == 0 or len(x_lower) == 0:
            intersections.append((None, None))
            continue

        coef1 = np.polyfit(x_upper, maxima_values[0], degree1)
        coef2 = np.polyfit(x_lower, minima_values[0], degree2)
        p1 = np.poly1d(coef1)
        p2 = np.poly1d(coef2)

        def find_intersection(x):
            return p1(x) - p2(x)

        try:
            x_intersection = fsolve(find_intersection, initial_guess)
            y_intersection = p1(x_intersection)
            intersections.append((x_intersection[0], y_intersection[0]))
        except Exception:
            intersections.append((None, None))

    return intersections


def _as_1d(spectrum):
    arr = np.asarray(spectrum, dtype=float)
    if arr.ndim != 1:
        raise ValueError("spectrum must be 1D.")
    return arr


def _resolve_range(range_spec, n_points, wavelength=None):
    """
    Resolve a range to index slice.
    range_spec can be:
    - None
    - (start, end) in index units
    - {"start": a, "end": b, "unit": "index"|"wavelength"}
    """
    if range_spec is None:
        return slice(0, n_points)

    if isinstance(range_spec, dict):
        start = range_spec.get("start", 0)
        end = range_spec.get("end", n_points)
        unit = range_spec.get("unit", "index")
    else:
        start, end = range_spec
        unit = "index"

    if unit == "index":
        start_idx = int(max(0, start))
        end_idx = int(min(n_points, end))
        return slice(start_idx, end_idx)

    if unit == "wavelength":
        if wavelength is None:
            raise ValueError("wavelength array is required for wavelength ranges.")
        wl = np.asarray(wavelength, dtype=float)
        start_idx = int(np.argmin(np.abs(wl - start)))
        end_idx = int(np.argmin(np.abs(wl - end)))
        if start_idx > end_idx:
            start_idx, end_idx = end_idx, start_idx
        return slice(start_idx, end_idx + 1)

    raise ValueError(f"Unsupported range unit: {unit}")


def _apply_smoothing(spectrum, smooth_width=None):
    if smooth_width is None:
        return spectrum
    return smooth_spectra(np.array([spectrum]), smooth_width)[0]


def find_peaks_in_range(
    spectrum,
    range_spec=None,
    wavelength=None,
    kind="min",
    top_n=1,
    sort_by="prominence",
    prominence=None,
    height=None,
    distance=None,
    width=None,
    smooth_width=None,
):
    """
    Find peaks or dips in a range.

    kind: "min" (resonance dip) or "max"
    sort_by: "prominence" | "height" | "index"
    """
    spectrum = _as_1d(spectrum)
    spectrum = _apply_smoothing(spectrum, smooth_width)

    sl = _resolve_range(range_spec, spectrum.size, wavelength)
    x = spectrum[sl]
    if kind == "min":
        data = -x
    else:
        data = x

    peaks, props = find_peaks(data, prominence=prominence, height=height, distance=distance, width=width)
    if peaks.size == 0:
        return []

    indices = peaks + (sl.start or 0)
    values = spectrum[indices]
    if kind == "min":
        values = spectrum[indices]

    items = []
    for i, idx in enumerate(indices):
        item = {
            "index": int(idx),
            "value": float(spectrum[idx]),
        }
        if wavelength is not None:
            item["wavelength"] = float(np.asarray(wavelength)[idx])
        for key, val in props.items():
            item[key] = float(val[i]) if np.ndim(val) else float(val)
        items.append(item)

    if sort_by == "prominence" and "prominences" in props:
        items.sort(key=lambda d: d.get("prominences", 0), reverse=True)
    elif sort_by == "height" and "peak_heights" in props:
        items.sort(key=lambda d: d.get("peak_heights", 0), reverse=True)
    elif sort_by == "index":
        items.sort(key=lambda d: d["index"])

    return items[:top_n] if top_n is not None else items


def build_envelope(spectrum, kind="max", range_spec=None, wavelength=None):
    """
    Build upper or lower envelope by interpolating between extrema.
    """
    spectrum = _as_1d(spectrum)
    sl = _resolve_range(range_spec, spectrum.size, wavelength)
    x = spectrum[sl]

    if kind == "max":
        peaks, _ = find_peaks(x)
    else:
        peaks, _ = find_peaks(-x)

    if peaks.size < 2:
        return None

    idx = peaks + (sl.start or 0)
    env = np.interp(np.arange(spectrum.size), idx, spectrum[idx])
    return env


def find_spr_by_envelopes(spectrum, range_spec=None, wavelength=None):
    """
    Estimate SPR as the minimum distance point between envelopes.
    """
    spectrum = _as_1d(spectrum)
    upper = build_envelope(spectrum, kind="max", range_spec=range_spec, wavelength=wavelength)
    lower = build_envelope(spectrum, kind="min", range_spec=range_spec, wavelength=wavelength)
    if upper is None or lower is None:
        return None

    sl = _resolve_range(range_spec, spectrum.size, wavelength)
    gap = upper[sl] - lower[sl]
    idx_local = int(np.argmin(gap))
    idx = (sl.start or 0) + idx_local
    item = {"index": idx, "value": float(spectrum[idx])}
    if wavelength is not None:
        item["wavelength"] = float(np.asarray(wavelength)[idx])
    return item


def find_inflection_points(spectrum, range_spec=None, wavelength=None, top_n=1, smooth_width=11):
    """
    Find inflection points by second derivative sign changes.
    """
    spectrum = _as_1d(spectrum)
    spectrum = _apply_smoothing(spectrum, smooth_width)

    sl = _resolve_range(range_spec, spectrum.size, wavelength)
    y = spectrum[sl]
    d2 = np.gradient(np.gradient(y))
    sign = np.sign(d2)
    crossings = np.where(np.diff(sign) != 0)[0]
    if crossings.size == 0:
        return []

    candidates = []
    for c in crossings:
        idx = (sl.start or 0) + c
        candidates.append({"index": int(idx), "value": float(spectrum[idx])})
    candidates = candidates[:top_n] if top_n is not None else candidates
    if wavelength is not None:
        wl = np.asarray(wavelength)
        for item in candidates:
            item["wavelength"] = float(wl[item["index"]])
    return candidates


def find_cladding_modes_around_spr(
    spectrum,
    spr_index,
    range_spec=None,
    wavelength=None,
    search_width=200,
    smooth_width=None,
):
    """
    Find nearest dips on both sides of an SPR index.
    """
    spectrum = _as_1d(spectrum)
    spectrum = _apply_smoothing(spectrum, smooth_width)

    left_range = (max(0, spr_index - search_width), spr_index)
    right_range = (spr_index, min(spectrum.size, spr_index + search_width))

    left = find_peaks_in_range(
        spectrum,
        range_spec=left_range,
        wavelength=wavelength,
        kind="min",
        top_n=1,
        sort_by="index",
    )
    right = find_peaks_in_range(
        spectrum,
        range_spec=right_range,
        wavelength=wavelength,
        kind="min",
        top_n=1,
        sort_by="index",
    )

    return {
        "left": left[0] if left else None,
        "right": right[0] if right else None,
    }


def _select_value(item, select):
    if item is None:
        return np.nan
    if select is None:
        return np.nan
    if "." in select:
        parts = select.split(".")
        current = item
        for part in parts:
            if current is None:
                return np.nan
            current = current.get(part)
        return float(current) if current is not None else np.nan
    return float(item.get(select)) if select in item else np.nan


def extract_traditional_features(spectra, configs, wavelength=None, verbose=False, logger=print):
    """
    Extract traditional demodulation features based on a config list.

    Each config item:
    {
        "name": "spr_index",
        "method": "spr_envelope" | "peak" | "inflection" | "cladding_around_spr",
        "params": {...},
        "select": "index" | "wavelength" | "value" | "left.index" | "right.index" | ...
    }
    """
    features = []
    feature_names = []
    feature_index_cols = []

    for i, cfg in enumerate(configs):
        feature_names.append(cfg.get("name", f"feature_{i}"))
        if cfg.get("select", "").endswith("index"):
            feature_index_cols.append(i)

    for s_idx, spectrum in enumerate(spectra):
        row = []
        for cfg in configs:
            method = cfg.get("method")
            params = dict(cfg.get("params", {}))
            select = cfg.get("select", "index")

            if method == "peak":
                items = find_peaks_in_range(spectrum, wavelength=wavelength, **params)
                row.append(_select_value(items[0] if items else None, select))
            elif method == "spr_envelope":
                item = find_spr_by_envelopes(spectrum, wavelength=wavelength, **params)
                row.append(_select_value(item, select))
            elif method == "inflection":
                items = find_inflection_points(spectrum, wavelength=wavelength, **params)
                row.append(_select_value(items[0] if items else None, select))
            elif method == "cladding_around_spr":
                spr_cfg = params.pop("spr", None)
                if spr_cfg is not None:
                    spr_item = find_spr_by_envelopes(spectrum, wavelength=wavelength, **spr_cfg)
                    spr_index = int(spr_item["index"]) if spr_item else None
                else:
                    spr_index = params.pop("spr_index", None)
                if spr_index is None:
                    row.append(np.nan)
                    continue
                item = find_cladding_modes_around_spr(
                    spectrum,
                    spr_index=spr_index,
                    wavelength=wavelength,
                    **params,
                )
                row.append(_select_value(item, select))
            else:
                raise ValueError(f"Unsupported traditional method: {method}")

        features.append(row)
        if verbose:
            logger(f"[traditional] spectrum={s_idx} features={row}")

    return np.asarray(features, dtype=float), feature_names, feature_index_cols
