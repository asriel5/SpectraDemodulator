import numpy as np

from ..analysis.performance import analyze_performance
from ..demodulation.demodulation import extract_features
from ..demodulation.ml_feature_extraction import extract_ml_features
from ..demodulation.modeling import evaluate_regression_model, fit_regression_model
from ..demodulation.feature_selection import select_features_by_correlation
from ..io.file_scanner import scan_spectrum_files
from ..io.label_mapper import build_label_map, load_label_table, map_files_to_labels
from ..io.spectrum_reader import read_spectra_file, read_single_spectrum_file
from ..preprocessing.preprocessing import preprocess_spectra
from ..visualization.report import save_basic_report
from ..plugins import DebugRecorder, FunctionDemodulator, PipelineContext
from ..plugins.registry import get_demodulator
from ..plugins.validators import validate_inputs


def load_dataset(
    spectra_root,
    label_file,
    file_patterns=(".txt", ".csv"),
    label_file_col="filename",
    label_col="label",
    key_mode="stem",
    key_func=None,
    key_normalizer=None,
    fuzzy=False,
    fuzzy_cutoff=0.85,
    file_mode="single",
    intensity_column=None,
    wavelength_column=None,
    wavelength_file=None,
    return_wavelength=False,
    skip_rows=0,
    comment=None,
    exclude_files=None,
):
    """
    Load spectra and labels using the IO + label mapping modules.

    file_mode:
    - "single": one file -> one spectrum
    - "row_spectra": one file -> multiple spectra (rows)
    - "col_spectra": one file -> multiple spectra (cols)
    """
    files = scan_spectrum_files(spectra_root, patterns=file_patterns, recursive=True)
    exclude = set(str(p) for p in (exclude_files or []))
    exclude.add(str(label_file))
    files = [p for p in files if str(p) not in exclude]
    label_table = load_label_table(label_file)
    label_map = build_label_map(
        label_table,
        file_col=label_file_col,
        label_col=label_col,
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

    spectra_list = []
    labels_list = []
    meta = []

    wavelength = None
    for path_str, label in mapped.items():
        if file_mode == "single":
            if return_wavelength:
                wl, spectrum = read_single_spectrum_file(
                    path_str,
                    intensity_column=intensity_column,
                    return_wavelength=True,
                    skip_rows=skip_rows,
                    comment=comment,
                )
                wavelength = wl
            else:
                spectrum = read_single_spectrum_file(
                    path_str,
                    intensity_column=intensity_column,
                    skip_rows=skip_rows,
                    comment=comment,
                )
            spectra_list.append(spectrum)
            labels_list.append(label)
            meta.append({"file": path_str, "index": None})
        else:
            spectra = read_spectra_file(
                path_str,
                mode=file_mode,
                intensity_column=intensity_column,
                wavelength_column=wavelength_column,
                wavelength_file=wavelength_file,
                return_wavelength=return_wavelength,
                skip_rows=skip_rows,
                comment=comment,
            )
            if return_wavelength:
                spectra, wavelength = spectra
            for idx, spectrum in enumerate(spectra):
                spectra_list.append(spectrum)
                labels_list.append(label)
                meta.append({"file": path_str, "index": idx})

    if return_wavelength:
        return np.array(spectra_list), np.array(labels_list), meta, missing, wavelength
    return np.array(spectra_list), np.array(labels_list), meta, missing


def apply_preprocessing_chain(spectra, chain=None):
    """
    Apply a sequence of preprocessing steps.

    chain: list of {"method": str, "params": dict}
    """
    if not chain:
        return spectra

    processed = spectra
    for step in chain:
        method = step.get("method")
        params = step.get("params", {})
        processed = preprocess_spectra(processed, method=method, params=params)
    return processed


def run_offline_pipeline(
    spectra,
    labels,
    preprocess_method=None,
    preprocess_params=None,
    preprocess_chain=None,
    feature_method="correlation",
    feature_params=None,
    traditional_feature_configs=None,
    ml_feature_method=None,
    ml_feature_params=None,
    feature_selection=None,
    model_type="linear",
    model_params=None,
    split_params=None,
    cv_params=None,
    performance_params=None,
    report_output=None,
    report_output_csv=None,
    report_output_model_csv=None,
    report_feature_index_cols=None,
    meta=None,
    wavelength=None,
    verbose=False,
    custom_demodulator=None,
    custom_demodulator_name=None,
    custom_demodulator_params=None,
    custom_stage="replace",
    custom_strict=False,
    custom_debug=False,
):
    """
    Full offline pipeline: preprocess -> features -> model fit/eval.
    """
    debug = DebugRecorder(enabled=bool(custom_debug))
    context = PipelineContext(
        spectra=spectra,
        labels=labels,
        meta=meta,
        wavelength=wavelength,
        config={
            "preprocess_method": preprocess_method,
            "preprocess_params": preprocess_params or {},
            "preprocess_chain": preprocess_chain or [],
            "feature_method": feature_method,
            "feature_params": feature_params or {},
            "traditional_feature_configs": traditional_feature_configs,
            "ml_feature_method": ml_feature_method,
            "ml_feature_params": ml_feature_params or {},
            "feature_selection": feature_selection or {},
            "model_type": model_type,
            "model_params": model_params or {},
            "split_params": split_params or {},
            "cv_params": cv_params or {},
            "performance_params": performance_params or {},
        },
        debug=debug,
    )
    validation = validate_inputs(spectra, labels, wavelength=wavelength)
    if not validation["ok"]:
        debug.warn("input validation failed", validation["stats"])
    else:
        debug.info("input validation ok", validation["stats"])

    adapter = None
    if custom_demodulator_name:
        adapter = get_demodulator(custom_demodulator_name)(
            params=custom_demodulator_params, debug=debug
        )
    elif custom_demodulator:
        if hasattr(custom_demodulator, "run"):
            adapter = custom_demodulator
            if hasattr(adapter, "debug"):
                adapter.debug = debug
        else:
            adapter = FunctionDemodulator(custom_demodulator, params=custom_demodulator_params, debug=debug)

    if adapter:
        info = adapter.identify(context)
        compatible = bool(info.get("compatible", True))
        reason = info.get("reason", "")
        if not compatible:
            msg = f"custom demodulator not compatible: {reason}"
            if custom_strict:
                raise ValueError(msg)
            debug.warn(msg)
        debug.info("custom demodulator loaded", {"name": getattr(adapter, "name", "custom")})

        if custom_stage == "replace":
            custom_result = adapter.run(context)
            context.artifacts.update(custom_result or {})
            return {
                "spectra": context.spectra,
                "features": context.get_artifact("features"),
                "labels": context.labels,
                "model": context.get_artifact("model"),
                "predictions": context.get_artifact("predictions"),
                "metrics": context.get_artifact("metrics"),
                "performance": context.get_artifact("performance"),
                "custom": context.artifacts,
                "debug": debug.to_dict() if custom_debug else None,
            }
        if custom_stage == "preprocess":
            custom_result = adapter.run(context) or {}
            spectra = custom_result.get("spectra", spectra)
            labels = custom_result.get("labels", labels)
            meta = custom_result.get("meta", meta)
            wavelength = custom_result.get("wavelength", wavelength)
            context.spectra = spectra
            context.labels = labels
            context.meta = meta
            context.wavelength = wavelength
    if preprocess_method:
        spectra = preprocess_spectra(spectra, method=preprocess_method, params=preprocess_params or {})
    spectra = apply_preprocessing_chain(spectra, preprocess_chain)

    if ml_feature_method:
        ml_result = extract_ml_features(
            spectra,
            method=ml_feature_method,
            params=ml_feature_params or {},
            verbose=verbose,
        )
        if len(ml_result) == 2:
            features, model_obj = ml_result
            feature_names, feature_index_cols = None, []
        else:
            features, model_obj, feature_names, feature_index_cols = ml_result
        extra = {"feature_model": model_obj, "feature_names": feature_names, "feature_index_cols": feature_index_cols}
    elif feature_method == "traditional":
        from ..demodulation.traditional_feature_extraction import extract_traditional_features

        configs = traditional_feature_configs or (feature_params or {}).get("configs")
        if not configs:
            raise ValueError("traditional feature extraction requires configs.")
        features, feature_names, feature_index_cols = extract_traditional_features(
            spectra, configs=configs, wavelength=wavelength, verbose=verbose
        )
        extra = {"feature_names": feature_names, "feature_index_cols": feature_index_cols}
        if report_feature_index_cols is None:
            report_feature_index_cols = feature_index_cols
    else:
        features = extract_features(spectra, method=feature_method, params=feature_params or {})
        extra = {}

    features = np.asarray(features)
    if features.ndim == 1:
        features = features.reshape(-1, 1)

    # Drop rows with NaN or inf before model fitting
    finite_mask = np.all(np.isfinite(features), axis=1) & np.isfinite(labels)
    if not np.all(finite_mask):
        if verbose:
            removed = int(np.sum(~finite_mask))
            print(f"[pipeline] dropping {removed} samples due to NaN/inf features or labels")
        features = features[finite_mask]
        labels = labels[finite_mask]
        if meta is not None:
            meta = [m for m, keep in zip(meta, finite_mask) if keep]

    # Feature selection (optional)
    selected_idx = None
    if feature_selection:
        method = feature_selection.get("method", "correlation")
        top_k = feature_selection.get("top_k", min(5, features.shape[1]))
        if method == "correlation":
            selected_idx, scores = select_features_by_correlation(features, labels, top_k=top_k)
            if verbose:
                print(f"[pipeline] feature_selection={method} selected={selected_idx.tolist()} scores={scores}")
            features = features[:, selected_idx]
            if extra.get("feature_names"):
                extra["feature_names"] = [extra["feature_names"][i] for i in selected_idx]
            if extra.get("feature_index_cols"):
                extra["feature_index_cols"] = [
                    j for j, i in enumerate(selected_idx) if i in extra["feature_index_cols"]
                ]
        else:
            raise ValueError(f"Unsupported feature selection method: {method}")

    # Train/test split or full fit
    if split_params:
        from sklearn.model_selection import train_test_split

        test_size = split_params.get("test_size", 0.2)
        random_state = split_params.get("random_state", 0)
        X_train, X_test, y_train, y_test = train_test_split(
            features, labels, test_size=test_size, random_state=random_state
        )
        model, train_predictions, train_metrics = fit_regression_model(
            X_train, y_train, model_type=model_type, params=model_params
        )
        test_predictions, test_metrics = evaluate_regression_model(model, X_test, y_test)
        metrics = {
            "train": train_metrics,
            "test": test_metrics,
        }
        predictions = model.predict(features)
        eval_predictions = test_predictions
        eval_metrics = test_metrics
    else:
        model, predictions, metrics = fit_regression_model(features, labels, model_type=model_type, params=model_params)
        eval_predictions, eval_metrics = evaluate_regression_model(model, features, labels)

    performance = analyze_performance(
        spectra=spectra,
        labels=labels,
        feature=features.squeeze() if features.shape[1] == 1 else None,
        **(performance_params or {}),
    )

    if report_output:
        save_basic_report(
            output_dir=report_output,
            spectra=spectra,
            labels=labels,
            predictions=predictions,
            performance=performance,
        )
    # Default model report output for advanced demodulation
    if report_output_csv and report_output_model_csv is None:
        if ml_feature_method or model_type not in ("linear",):
            report_output_model_csv = str(report_output_csv).replace(".csv", "_model.csv")

    if report_output_csv:
        from ..visualization.report import save_feature_report

        save_feature_report(
            output_csv=report_output_csv,
            features=features,
            labels=labels,
            predictions=predictions,
            meta=meta,
            model=model,
            wavelength=wavelength,
            feature_index_cols=report_feature_index_cols,
            feature_names=extra.get("feature_names"),
            extra_columns={"selected_idx": "" if selected_idx is None else str(selected_idx.tolist())},
        )
        if report_output_model_csv:
            from ..visualization.report import save_model_report

            save_model_report(
                output_csv=report_output_model_csv,
                model_type=model_type,
                metrics=eval_metrics if split_params else metrics,
                params=model_params or {},
            )

    if cv_params:
        from sklearn.model_selection import KFold

        k = cv_params.get("k", 5)
        shuffle = cv_params.get("shuffle", True)
        random_state = cv_params.get("random_state", 0)
        cv_metrics = []
        kf = KFold(n_splits=k, shuffle=shuffle, random_state=random_state)
        for train_idx, test_idx in kf.split(features):
            X_train, X_test = features[train_idx], features[test_idx]
            y_train, y_test = labels[train_idx], labels[test_idx]
            model, _, _ = fit_regression_model(X_train, y_train, model_type=model_type, params=model_params)
            _, fold_metrics = evaluate_regression_model(model, X_test, y_test)
            cv_metrics.append(fold_metrics)
        extra["cv_metrics"] = cv_metrics

    if adapter and custom_stage in ("postprocess", "augment"):
        context.set_artifact("features", features)
        context.set_artifact("predictions", predictions)
        context.set_artifact("model", model)
        context.set_artifact("metrics", metrics)
        context.set_artifact("performance", performance)
        custom_result = adapter.run(context) or {}
        context.artifacts.update(custom_result)
        extra["custom"] = context.artifacts

    return {
        "spectra": spectra,
        "features": features,
        "labels": labels,
        "model": model,
        "predictions": predictions,
        "metrics": metrics,
        "eval_predictions": eval_predictions,
        "eval_metrics": eval_metrics,
        "performance": performance,
        "selected_feature_indices": selected_idx,
        **extra,
        "debug": debug.to_dict() if custom_debug else None,
    }


class OfflinePipeline:
    """
    Offline pipeline wrapper for dataset loading + processing.
    """

    def __init__(self, config=None):
        self.config = config or {}

    def load(self):
        cfg = self.config.get("dataset", {})
        return load_dataset(**cfg)

    def run(self, spectra, labels):
        cfg = self.config.get("pipeline", {})
        return run_offline_pipeline(spectra, labels, **cfg)
