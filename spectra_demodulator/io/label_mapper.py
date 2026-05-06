import json
from difflib import get_close_matches
from pathlib import Path

import pandas as pd


def load_label_table(path):
    """
    Load label table from csv/txt/json/yaml.
    Returns a pandas DataFrame.
    """
    path = Path(path)
    suffix = path.suffix.lower()

    if suffix in (".csv", ".txt", ".tsv"):
        return pd.read_csv(path, sep=None, engine="python")

    if suffix in (".json",):
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            data = [data]
        return pd.DataFrame(data)

    if suffix in (".yaml", ".yml"):
        try:
            import yaml  # type: ignore
        except Exception as exc:
            raise RuntimeError("PyYAML is required to read yaml files.") from exc
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            data = [data]
        return pd.DataFrame(data)

    raise ValueError(f"Unsupported label file type: {suffix}")


def _apply_key_mode(raw, key_mode):
    if key_mode == "stem":
        return Path(raw).stem
    if key_mode == "name":
        return Path(raw).name
    if key_mode == "path":
        return str(Path(raw))
    raise ValueError(f"Unsupported key_mode: {key_mode}")


def numeric_key(value, decimals=6):
    """
    Normalize numeric-like keys to a fixed decimal format.
    """
    try:
        return f"{float(value):.{decimals}f}"
    except Exception:
        return str(value)


def normalize_key(value):
    """
    Normalize keys for fuzzy matching.
    """
    text = str(value).strip().lower()
    text = text.replace(" ", "").replace("_", "").replace("-", "")
    return text


def build_label_map(
    label_table,
    file_col="filename",
    label_col="label",
    key_mode="stem",
    key_func=None,
    key_normalizer=None,
):
    """
    Build a mapping {file_key: label}.

    key_mode:
    - "stem": use file stem without suffix.
    - "name": use full filename.
    - "path": use full path string.
    """
    if file_col not in label_table.columns:
        raise ValueError(f"Missing column '{file_col}' in label table.")
    if label_col not in label_table.columns:
        raise ValueError(f"Missing column '{label_col}' in label table.")

    mapping = {}
    for _, row in label_table.iterrows():
        raw = str(row[file_col])
        key = _apply_key_mode(raw, key_mode)
        if key_func:
            key = key_func(key)
        if key_normalizer:
            key = key_normalizer(key)
        mapping[key] = row[label_col]
    return mapping


def map_files_to_labels(
    files,
    label_map,
    key_mode="stem",
    key_func=None,
    key_normalizer=None,
    fuzzy=False,
    cutoff=0.85,
    strict=False,
):
    """
    Map spectrum files to labels using label_map.
    """
    mapped = {}
    missing = []

    label_keys = list(label_map.keys())
    for path in files:
        path = Path(path)
        key = _apply_key_mode(path, key_mode)
        if key_func:
            key = key_func(key)
        if key_normalizer:
            key = key_normalizer(key)

        if key in label_map:
            mapped[str(path)] = label_map[key]
        else:
            if fuzzy:
                matches = get_close_matches(key, label_keys, n=1, cutoff=cutoff)
                if matches:
                    mapped[str(path)] = label_map[matches[0]]
                else:
                    missing.append(str(path))
            else:
                missing.append(str(path))

    if strict and missing:
        raise ValueError(f"Missing labels for {len(missing)} files.")

    return mapped, missing
