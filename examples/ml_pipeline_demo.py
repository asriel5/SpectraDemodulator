from pathlib import Path

from spectra_demodulator import (
    load_dataset,
    numeric_key,
    normalize_key,
    run_offline_pipeline,
)


def main():
    root = Path(__file__).resolve().parents[2]
    data_root = root / "Data" / "原始光谱"
    label_file = root / "Data" / "label.csv"

    spectra, labels, meta, missing = load_dataset(
        spectra_root=str(data_root),
        label_file=str(label_file),
        label_file_col="namew",
        label_col="label",
        key_mode="stem",
        key_func=lambda k: numeric_key(k, decimals=6),
        key_normalizer=normalize_key,
        fuzzy=True,
        file_mode="single",
        return_wavelength=False,
    )

    out_dir = root / "SpectraDemodulator" / "examples" / "ml_report"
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
        report_output=str(out_dir),
        report_output_csv=str(out_dir / "features_report.csv"),
        meta=meta,
        verbose=True,
    )

    print("metrics:", result["metrics"])
    print("cv_metrics:", result.get("cv_metrics"))


if __name__ == "__main__":
    main()
