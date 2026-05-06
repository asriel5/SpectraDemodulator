# Reports and Feature CSV

This guide explains report outputs (PNG + CSV).

## 1. Basic Report (plots)

### `save_basic_report(output_dir, spectra, labels, predictions=None, performance=None, prefix="report")`
Creates:
- `*_mean_spectrum.png`
- `*_actual_vs_predicted.png`
- `*_error_distribution.png`
- `*_summary.txt`

Example:
```python
from spectra_demodulator import save_basic_report

save_basic_report(
    output_dir=r"I:\others\TFBGDemodulation\SpectraDemodulator\examples\report_out",
    spectra=spectra,
    labels=labels,
    predictions=predictions,
    performance=performance,
)
```

## 2. Feature CSV Report

### `save_feature_report(output_csv, features, labels, predictions, meta=None, model=None, wavelength=None, feature_index_cols=None)`
Creates a CSV where each row corresponds to one spectrum.

Columns:
- `id`: file stem or `stem_index` for multi-spectra files
- `file`: full file path
- `label_true`
- `label_pred`
- `feature_0 ... feature_n`
- `feature_i_wl` (if `wavelength` + `feature_index_cols` provided)
- `selected_idx` (if feature selection enabled)
- `model_coef`, `model_intercept`

Example:
```python
from spectra_demodulator import save_feature_report

save_feature_report(
    output_csv=r"I:\others\TFBGDemodulation\SpectraDemodulator\examples\report_out\features_report.csv",
    features=features,
    labels=labels,
    predictions=predictions,
    meta=meta,
    model=model,
    wavelength=wavelength,
    feature_index_cols=[0],   # map feature_0 (index) to wavelength
)
```

## 3. Pipeline CSV Output

If you call `run_offline_pipeline(...)` with:
```python
report_output_csv="...\\features_report.csv",
meta=meta,
wavelength=wavelength,
report_feature_index_cols=[0],
```
the CSV will be generated automatically.

## 4. Model CSV Report (Advanced)

If ML features or a non-linear model is used, a separate model report CSV is generated
by default (or you can specify `report_output_model_csv`).

Example:
```python
result = run_offline_pipeline(
    spectra,
    labels,
    ml_feature_method="pca",
    ml_feature_params={"n_components": 6},
    model_type="svr",
    model_params={"C": 1.0},
    report_output_csv=r"...\features_report.csv",
    report_output_model_csv=r"...\model_report.csv",
)
```

The model CSV contains metrics and parameters for the model run.
