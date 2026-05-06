# IO Guide (Spectra + Labels)

This guide documents the IO utilities for reading spectra files and label metadata.

## 1. File Scanning

### `scan_spectrum_files(root, patterns=(".txt", ".csv"), recursive=True)`
Scan a folder and return a list of matching spectrum file paths.

Example:
```python
from spectra_demodulator import scan_spectrum_files

files = scan_spectrum_files(
    root=r"I:\others\TFBGDemodulation\Data\原始光谱",
    patterns=(".txt", ".csv"),
    recursive=True,
)
```

## 2. Spectrum Reading

### `read_single_spectrum_file(path, intensity_column=None, return_wavelength=False, dtype="float32", skip_rows=0, comment=None)`
Read a single spectrum file.

Rules:
- 1 column: intensity
- 2+ columns: intensity column defaults to last column
- if `return_wavelength=True`, the first column is treated as wavelength

Example:
```python
from spectra_demodulator import read_single_spectrum_file

wavelength, intensity = read_single_spectrum_file(
    path=r"I:\others\TFBGDemodulation\Data\原始光谱\0.000000.txt",
    return_wavelength=True,
    skip_rows=1,       # skip header lines
    comment="#",       # ignore comment lines
)
```

### `read_spectra_file(path, mode="auto", dtype="float32", intensity_column=None, wavelength_column=None, return_wavelength=False, wavelength_file=None, skip_rows=0, comment=None)`
Read spectra from a file that may contain multiple spectra.

Modes:
- `single`: one file -> one spectrum (wraps `read_single_spectrum_file`)
- `row_spectra`: each row is one spectrum
- `col_spectra`: each column is one spectrum
- `auto`: heuristic inference

Wavelength options:
- `wavelength_column`: column index in the same file (will be removed from intensity data)
- `wavelength_file`: separate file containing wavelength (single column)
- `return_wavelength=True` returns `(spectra, wavelength)`

Examples:
```python
from spectra_demodulator import read_spectra_file

# Single spectrum
spectra = read_spectra_file("spectrum.txt", mode="single")

# Multiple spectra, rows
spectra = read_spectra_file("multi.csv", mode="row_spectra")

# Multiple spectra + wavelength in a separate file
spectra, wavelength = read_spectra_file(
    "multi.csv",
    mode="row_spectra",
    wavelength_file="wavelength.txt",
    return_wavelength=True,
)
```

## 4. Flexible Reader (Advanced)

### `read_spectra_flexible(...)`
Use this when file formats vary (headers, metadata lines, different columns).

Key parameters:
- `mode`: `auto` / `single`
- `orientation`: `row` / `col`
- `wavelength_column`: index or name
- `label_column`: index or name (label in the same file)
- `header_mode`: `infer` (auto detect header) or `none`
- `skip_rows`: number of header lines to skip
- `comment`: comment marker (e.g. `#`)

Example (OVA file with header and many columns):
```python
from spectra_demodulator import read_spectra_flexible

res = read_spectra_flexible(
    r"I:\others\TFBGDemodulation\Data\dataExa\OVA-1.txt",
    wavelength_column="X Axis - Wavelength (nm)",
    label_column=None,
    header_mode="infer",
)
spectra = res["spectra"]
wavelength = res["wavelength"]
```

Example (label in last column):
```python
res = read_spectra_flexible(
    "dataset_with_labels.csv",
    label_column=-1,
    header_mode="infer",
)
spectra = res["spectra"]
labels = res["labels"]
```

### `load_dataset_flexible(...)`
Loads a dataset with mixed file formats and variable lengths.

Example:
```python
from spectra_demodulator import load_dataset_flexible, numeric_key

spectra, labels, meta, missing, mismatched = load_dataset_flexible(
    spectra_root=r"I:\others\TFBGDemodulation\Data\dataExa",
    label_file=r"I:\others\TFBGDemodulation\Data\label.csv",
    label_file_col="namew",
    label_cols=("label",),
    key_mode="stem",
    key_func=lambda k: numeric_key(k, decimals=6),
    reader_params={
        "header_mode": "infer",
        "orientation": "row",
    },
    on_mismatch="warn_skip",
)
```

### `save_spectra_labels_csv(spectra, labels, spectra_csv, labels_csv)`
Save spectra and labels into separate CSV files.
## 3. Label Reading + Mapping

### `load_label_table(path)`
Load label data from CSV/TXT/JSON/YAML into a DataFrame.

### `build_label_map(label_table, file_col="filename", label_col="label", key_mode="stem", key_func=None, key_normalizer=None)`
Create a mapping `{file_key: label}`.

### `map_files_to_labels(files, label_map, key_mode="stem", key_func=None, key_normalizer=None, fuzzy=False, cutoff=0.85, strict=False)`
Match files to labels.

Key strategies:
- `key_mode="stem"`: use filename without extension
- `key_mode="name"`: use full filename
- `key_mode="path"`: use full path

Helpers:
- `numeric_key(value, decimals=6)` to align numeric naming (e.g., `0` -> `0.000000`)
- `normalize_key(value)` to normalize text naming (e.g., `exp-1`, `exp_1`, `exp1`)

Example:
```python
from spectra_demodulator import (
    load_label_table,
    build_label_map,
    map_files_to_labels,
    numeric_key,
    normalize_key,
)

labels = load_label_table("label.csv")
label_map = build_label_map(
    labels,
    file_col="namew",
    label_col="label",
    key_mode="stem",
    key_func=lambda k: numeric_key(k, decimals=6),
    key_normalizer=normalize_key,
)

mapped, missing = map_files_to_labels(
    files,
    label_map,
    key_mode="stem",
    key_func=lambda k: numeric_key(k, decimals=6),
    key_normalizer=normalize_key,
    fuzzy=True,
    cutoff=0.85,
)
```
---

pipline中的具体使用示例：

### 1) 有表头、带注释
```python
spectra, labels, meta, missing = load_dataset(
spectra_root=r"I:\others\TFBGDemodulation\Data\原始光谱",
label_file=r"I:\others\TFBGDemodulation\Data\label.csv",
label_file_col="namew",
label_col="label",
file_mode="single",
skip_rows=2,          # 忽略前2行
comment="#",          # 忽略以 # 开头的注释行
)
```
### 2) 文件名是数字或带小数（0, 4.963797 vs 4.963797.txt）
```python
from spectra_demodulator import numeric_key

spectra, labels, meta, missing = load_dataset(
...,
key_mode="stem",
key_func=lambda k: numeric_key(k, decimals=6),
)
```
### 3) 文件名是 exp-1 / exp_1 / exp1 这类
```python
from spectra_demodulator import normalize_key

spectra, labels, meta, missing = load_dataset(
...,
key_mode="stem",
key_normalizer=normalize_key,
fuzzy=True,
fuzzy_cutoff=0.85,
)
```


### 4) 读取波长（单光谱文件第一列为波长）
```python
spectra, labels, meta, missing, wavelength = load_dataset(
...,
file_mode="single",
return_wavelength=True
)
```
### 5) 多光谱文件 + 独立波长文件
```python
spectra, labels, meta, missing, wavelength = load_dataset(
...,
file_mode="row_spectra",
wavelength_file=r"I:\others\TFBGDemodulation\Data\wavelength.txt",
return_wavelength=True
)
```
