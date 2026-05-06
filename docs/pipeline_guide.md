# Offline Pipeline Guide

This guide documents the unified offline pipeline and parameters.

## 1. Dataset Loading

### `load_dataset(...)`
Parameters:
- `spectra_root`: root folder of spectra files
- `label_file`: label file path
- `file_patterns`: tuple of extensions, e.g. `(".txt", ".csv")`
- `label_file_col`: label table column for filenames (default: `filename`)
- `label_col`: label table column for target values (default: `label`)
- `key_mode`: `stem` / `name` / `path`
- `key_func`: optional function to normalize keys
- `key_normalizer`: optional normalizer (e.g., `normalize_key`)
- `fuzzy`: enable fuzzy matching
- `fuzzy_cutoff`: fuzzy matching threshold
- `file_mode`: `single` / `row_spectra` / `col_spectra`
- `intensity_column`: optional intensity column index
- `wavelength_column`: optional wavelength column index (same file)
- `wavelength_file`: optional wavelength file path
- `return_wavelength`: return `(spectra, labels, meta, missing, wavelength)`
- `skip_rows`: ignore header lines
- `comment`: ignore comment lines
- `exclude_files`: list of file paths to ignore

Example:
```python
from spectra_demodulator import load_dataset, numeric_key, normalize_key

spectra, labels, meta, missing, wavelength = load_dataset(
    spectra_root=r"I:\others\TFBGDemodulation\Data\原始光谱",
    label_file=r"I:\others\TFBGDemodulation\Data\label.csv",
    label_file_col="namew",
    label_col="label",
    key_mode="stem",
    key_func=lambda k: numeric_key(k, decimals=6),
    key_normalizer=normalize_key,
    fuzzy=True,
    fuzzy_cutoff=0.85,
    file_mode="single",
    skip_rows=0,
    return_wavelength=True,
)
```

## 2. Preprocessing Chain

### `apply_preprocessing_chain(spectra, chain)`
Apply a list of preprocessing steps.

Each step is:
```python
{"method": "clean", "params": {"nan_value": 0.0}}
```

Supported methods:
- `clean`
- `baseline`
- `normalize`
- `smooth`
- `fourier`
- `savitzky_golay`
- `crop`
- `detect_peaks`

## 3. Unified Pipeline

### `run_offline_pipeline(...)`
Parameters:
- `spectra`, `labels`: numpy arrays
- `preprocess_method`: single preprocessing method
- `preprocess_params`: params for single method
- `preprocess_chain`: list of preprocessing steps
- `feature_method`: classical feature extractor (`area`, `cmd`, `correlation`, `traditional`)
- `feature_params`: params for classical extractor
- `traditional_feature_configs`: list of traditional peak/SPR configs (when `feature_method="traditional"`)
- `ml_feature_method`: `pca`, `ica`, `svd`, `nmf`
- `ml_feature_params`: params for ML feature extractor
- `feature_selection`: e.g. `{"method": "correlation", "top_k": 5}`
- `model_type`: `linear`, `svr`, `rf`, `gpr`
- `model_params`: params for model
- `split_params`: e.g. `{"test_size": 0.2, "random_state": 0}`
- `cv_params`: e.g. `{"k": 5, "shuffle": True, "random_state": 0}`
- `performance_params`: params for performance analysis
- `report_output`: output folder for plots
- `report_output_csv`: output CSV for feature report
- `report_feature_index_cols`: list of feature indices to map to wavelength
- `meta`: list of per-spectrum metadata
- `wavelength`: wavelength array (optional)

Example:
```python
from spectra_demodulator import run_offline_pipeline

result = run_offline_pipeline(
    spectra,
    labels,
    preprocess_chain=[
        {"method": "clean", "params": {"nan_value": 0.0}},
        {"method": "baseline", "params": {"baseline_method": "poly", "degree": 2}},
        {"method": "normalize", "params": {"norm_method": "minmax"}},
    ],
    feature_method="correlation",
    model_type="linear",
    report_output=r"I:\others\TFBGDemodulation\SpectraDemodulator\examples\report_out",
    report_output_csv=r"I:\others\TFBGDemodulation\SpectraDemodulator\examples\report_out\features_report.csv",
    meta=meta,
)
```

### Traditional Features Example
```python
traditional_configs = [
    {
        "name": "spr_index",
        "method": "spr_envelope",
        "params": {"range_spec": {"start": 1500, "end": 3000, "unit": "index"}},
        "select": "index",
    },
    {
        "name": "left_cladding_index",
        "method": "cladding_around_spr",
        "params": {
            "spr": {"range_spec": {"start": 1500, "end": 3000, "unit": "index"}},
            "search_width": 200,
        },
        "select": "left.index",
    },
]

result = run_offline_pipeline(
    spectra,
    labels,
    feature_method="traditional",
    traditional_feature_configs=traditional_configs,
    model_type="linear",
    report_output_csv=r"...\features_report.csv",
    wavelength=wavelength,
)
```

### ML Features + Selection + Train/Test + CV Example
```python
result = run_offline_pipeline(
    spectra,
    labels,
    ml_feature_method="pca",
    ml_feature_params={"n_components": 8, "scale": True},
    feature_selection={"method": "correlation", "top_k": 5},
    model_type="svr",
    model_params={"C": 1.0, "epsilon": 0.1},
    split_params={"test_size": 0.2, "random_state": 42},
    cv_params={"k": 5, "shuffle": True, "random_state": 42},
    report_output_csv=r"...\features_report.csv",
)
```

## 4. Pipeline Wrapper

### `OfflinePipeline(config)`
Use a dictionary config to run end-to-end.

Example:
```python
from spectra_demodulator import OfflinePipeline

cfg = {
    "dataset": {
        "spectra_root": r"I:\others\TFBGDemodulation\Data\原始光谱",
        "label_file": r"I:\others\TFBGDemodulation\Data\label.csv",
        "label_file_col": "namew",
        "label_col": "label",
        "key_mode": "stem",
    },
    "pipeline": {
        "preprocess_chain": [
            {"method": "clean", "params": {"nan_value": 0.0}},
            {"method": "normalize", "params": {"norm_method": "minmax"}},
        ],
        "feature_method": "correlation",
        "model_type": "linear",
    },
}

pipe = OfflinePipeline(cfg)
spectra, labels, meta, missing = pipe.load()
result = pipe.run(spectra, labels)
```
