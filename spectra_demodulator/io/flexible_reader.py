import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd


_NUM_RE = re.compile(r"^[\s]*[-+]?\d*\.?\d+([eE][-+]?\d+)?[\s]*$")


def _is_numeric_token(token):
    return bool(_NUM_RE.match(token))


def _split_line(line):
    return re.split(r"[\s,;\t]+", line.strip())


def detect_data_start(path, max_lines=200):
    """
    Detect the first numeric row in a text file.
    Returns (start_index, header_index or None).
    """
    lines = Path(path).read_text(encoding="utf-8", errors="ignore").splitlines()
    header_idx = None
    for i, line in enumerate(lines[:max_lines]):
        if not line.strip():
            continue
        parts = _split_line(line)
        if parts and all(_is_numeric_token(p) for p in parts if p):
            # Previous non-empty line may be a header row
            prev_idx = i - 1
            while prev_idx >= 0 and not lines[prev_idx].strip():
                prev_idx -= 1
            if prev_idx >= 0:
                prev_parts = _split_line(lines[prev_idx])
                if len(prev_parts) == len(parts) and any(not _is_numeric_token(p) for p in prev_parts):
                    header_idx = prev_idx
            return i, header_idx
    return 0, None


def _read_table(path, skip_rows=0, header=None, comment=None, sep=None, dtype="float32"):
    return pd.read_csv(
        path,
        header=header,
        skiprows=skip_rows,
        comment=comment,
        sep=sep,
        engine="python",
    )


def read_spectra_flexible(
    path,
    mode="auto",
    orientation="row",
    wavelength_column=None,
    label_column=None,
    header_mode="infer",
    skip_rows=0,
    comment=None,
    sep=None,
    dtype="float32",
):
    """
    Read spectra from a file with flexible format.

    Returns a dict:
    {
        "spectra": np.ndarray (n_samples, n_points),
        "labels": np.ndarray or None,
        "wavelength": np.ndarray or None,
        "meta": dict
    }
    """
    start_idx, header_idx = detect_data_start(path)
    if header_mode == "infer" and header_idx is not None:
        header = 0
        skip = max(skip_rows, header_idx)
    else:
        header = None
        skip = max(skip_rows, start_idx)

    df = _read_table(path, skip_rows=skip, header=header, comment=comment, sep=sep, dtype=dtype)
    if header is None:
        df.columns = [f"col_{i}" for i in range(df.shape[1])]

    wavelength = None
    labels = None

    if wavelength_column is not None:
        col = wavelength_column
        if isinstance(col, str):
            wavelength = df[col].to_numpy()
            df = df.drop(columns=[col])
        else:
            wavelength = df.iloc[:, int(col)].to_numpy()
            df = df.drop(df.columns[int(col)], axis=1)

    if label_column is not None:
        col = label_column
        if isinstance(col, str):
            labels = df[col].to_numpy()
            df = df.drop(columns=[col])
        else:
            labels = df.iloc[:, int(col)].to_numpy()
            df = df.drop(df.columns[int(col)], axis=1)

    arr = df.to_numpy(dtype=float)

    if mode == "single":
        spectra = arr.reshape(1, -1) if arr.ndim == 1 else arr[:, -1].reshape(1, -1) if arr.shape[1] > 1 else arr.reshape(1, -1)
    else:
        if orientation == "col":
            arr = arr.T
        spectra = arr if arr.ndim == 2 else arr.reshape(1, -1)

    return {
        "spectra": spectra,
        "labels": labels,
        "wavelength": wavelength,
        "meta": {"path": str(path)},
    }


def load_dataset_flexible(
    spectra_root,
    label_file=None,
    label_file_col="filename",
    label_cols=("label",),
    key_mode="stem",
    key_func=None,
    key_normalizer=None,
    fuzzy=False,
    fuzzy_cutoff=0.85,
    file_patterns=(".txt", ".csv"),
    reader_params=None,
    on_mismatch="warn_skip",
):
    """
    Load a dataset with flexible IO.
    Returns (spectra, labels, meta, missing, mismatched).
    """
    from .file_scanner import scan_spectrum_files
    from .label_mapper import build_label_map, load_label_table, map_files_to_labels

    reader_params = reader_params or {}
    files = scan_spectrum_files(spectra_root, patterns=file_patterns, recursive=True)

    label_map = None
    if label_file is not None:
        label_table = load_label_table(label_file)
        label_map = build_label_map(
            label_table,
            file_col=label_file_col,
            label_col=label_cols[0],
            key_mode=key_mode,
            key_func=key_func,
            key_normalizer=key_normalizer,
        )
        mapped, missing = map_files_to_labels(
            files,
            label_map,
            key_mode=key_mode,
            key_func=key_func,
            key_normalizer=key_normalizer,
            fuzzy=fuzzy,
            cutoff=fuzzy_cutoff,
            strict=False,
        )
    else:
        mapped = {str(p): None for p in files}
        missing = []

    spectra_list = []
    labels_list = []
    meta = []
    mismatched = []
    target_len = None

    for path_str, mapped_label in mapped.items():
        result = read_spectra_flexible(path_str, **reader_params)
        spectra = result["spectra"]
        labels_in_file = result["labels"]

        for i, spectrum in enumerate(spectra):
            if target_len is None:
                target_len = spectrum.size
            if spectrum.size != target_len:
                msg = f"Length mismatch: {path_str} (len={spectrum.size})"
                mismatched.append(path_str)
                if on_mismatch == "warn_skip":
                    warnings.warn(msg)
                    continue
                if on_mismatch == "error":
                    raise ValueError(msg)

            spectra_list.append(spectrum)
            if labels_in_file is not None:
                labels_list.append(labels_in_file[i] if labels_in_file.ndim > 0 else labels_in_file)
            else:
                labels_list.append(mapped_label)
            meta.append({"file": path_str, "index": i})

    return (
        np.array(spectra_list),
        np.array(labels_list),
        meta,
        missing,
        mismatched,
    )


def save_spectra_labels_csv(spectra, labels, spectra_csv, labels_csv):
    """
    Save spectra and labels to CSV files.
    """
    spectra = np.asarray(spectra)
    labels = np.asarray(labels)
    Path(spectra_csv).parent.mkdir(parents=True, exist_ok=True)
    Path(labels_csv).parent.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(spectra).to_csv(spectra_csv, index=False)
    pd.DataFrame(labels).to_csv(labels_csv, index=False)
