from pathlib import Path

from spectra_demodulator import (
    load_dataset,
    normalize_key,
    numeric_key,
    run_offline_pipeline,
)


def main():
    root = Path(__file__).resolve().parents[2]
    data_root = root / "Data" / "原始光谱"
    label_file = root / "Data" / "label.csv"

    spectra, labels, meta, missing, wavelength = load_dataset(
        spectra_root=str(data_root),
        label_file=str(label_file),
        label_file_col="namew",
        label_col="label",
        key_mode="stem",
        key_func=lambda k: numeric_key(k, decimals=6),
        key_normalizer=normalize_key,
        fuzzy=True,
        file_mode="single",
        return_wavelength=True,
    )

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
        {
            "name": "right_cladding_index",
            "method": "cladding_around_spr",
            "params": {
                "spr": {"range_spec": {"start": 1500, "end": 3000, "unit": "index"}},
                "search_width": 200,
            },
            "select": "right.index",
        },
    ]

    out_dir = root / "SpectraDemodulator" / "examples" / "traditional_report"
    result = run_offline_pipeline(
        spectra,
        labels,
        preprocess_chain=[
            {"method": "clean", "params": {"nan_value": 0.0}},
            {"method": "normalize", "params": {"norm_method": "minmax"}},
        ],
        feature_method="traditional",
        traditional_feature_configs=traditional_configs,
        model_type="linear",
        report_output=str(out_dir),
        report_output_csv=str(out_dir / "features_report.csv"),
        meta=meta,
        wavelength=wavelength,
        verbose=True,
    )

    print("metrics:", result["metrics"])
    print("performance:", result["performance"])


if __name__ == "__main__":
    main()
