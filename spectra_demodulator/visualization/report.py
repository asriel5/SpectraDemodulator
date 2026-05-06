import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def _save_fig(path, fig):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.show()
    plt.close(fig)


def _plot_mean_spectrum(mean_spectrum):
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(mean_spectrum, color="g", linewidth=1.5)
    ax.set_xlabel("Wavelength")
    ax.set_ylabel("Intensity")
    ax.set_title("Mean Spectrum")
    ax.grid(True)
    return fig


def _plot_actual_vs_predicted(actual, predicted):
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(actual, predicted, color="r", alpha=0.7, edgecolors="k")
    ax.plot([min(actual), max(actual)], [min(actual), max(actual)], color="k", linestyle="--", label="Perfect")
    ax.set_xlabel("Actual Label")
    ax.set_ylabel("Predicted Label")
    ax.set_title("Actual vs Predicted")
    ax.legend()
    ax.grid(True)
    return fig


def _plot_error_distribution(actual, predicted):
    errors = actual - predicted
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.hist(errors, bins=30, color="purple", edgecolor="k", alpha=0.7)
    ax.set_xlabel("Error")
    ax.set_ylabel("Frequency")
    ax.set_title("Error Distribution")
    ax.grid(True)
    return fig


def save_basic_report(output_dir, spectra, labels, predictions=None, performance=None, prefix="report"):
    """
    Save basic plots for spectra, prediction, and error distribution.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    spectra = np.asarray(spectra, dtype=float)
    labels = np.asarray(labels, dtype=float)

    mean_spectrum = np.mean(spectra, axis=0)
    fig = _plot_mean_spectrum(mean_spectrum)
    _save_fig(output_dir / f"{prefix}_mean_spectrum.png", fig)

    if predictions is not None:
        predictions = np.asarray(predictions, dtype=float)
        fig = _plot_actual_vs_predicted(labels, predictions)
        _save_fig(output_dir / f"{prefix}_actual_vs_predicted.png", fig)

        fig = _plot_error_distribution(labels, predictions)
        _save_fig(output_dir / f"{prefix}_error_distribution.png", fig)

    if performance is not None:
        summary_path = output_dir / f"{prefix}_summary.txt"
        lines = []
        for key, value in performance.items():
            lines.append(f"{key}: {value}")
        summary_path.write_text("\n".join(lines), encoding="utf-8")


def _format_sample_id(meta_item):
    if not meta_item:
        return ""
    file_path = Path(meta_item.get("file", ""))
    stem = file_path.stem
    index = meta_item.get("index", None)
    if index is None:
        return stem
    return f"{stem}_{index}"


def _model_params(model):
    if hasattr(model, "coef_"):
        coef = model.coef_
        intercept = getattr(model, "intercept_", None)
        return coef, intercept
    return None, None


def save_feature_report(
    output_csv,
    features,
    labels,
    predictions,
    meta=None,
    model=None,
    wavelength=None,
    feature_index_cols=None,
    feature_names=None,
    extra_columns=None,
):
    """
    Save per-spectrum features and predictions to CSV.
    """
    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    features = np.asarray(features)
    labels = np.asarray(labels)
    predictions = np.asarray(predictions)

    if features.ndim == 1:
        features = features.reshape(-1, 1)

    coef, intercept = _model_params(model)
    if coef is not None:
        coef_str = ",".join([str(x) for x in np.ravel(coef)])
    else:
        coef_str = ""
    intercept_str = "" if intercept is None else str(intercept)

    if feature_names and len(feature_names) == features.shape[1]:
        feature_cols = list(feature_names)
    else:
        feature_cols = [f"feature_{i}" for i in range(features.shape[1])]

    header = ["id", "file", "label_true", "label_pred"] + feature_cols
    if extra_columns:
        header += list(extra_columns.keys())
    if wavelength is not None and feature_index_cols:
        header += [f"feature_{i}_wl" for i in feature_index_cols]
    header += ["model_coef", "model_intercept"]

    with output_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for i in range(features.shape[0]):
            meta_item = meta[i] if meta and i < len(meta) else None
            sample_id = _format_sample_id(meta_item)
            file_path = meta_item.get("file") if meta_item else ""
            row = [
                sample_id,
                file_path,
                labels[i],
                predictions[i],
            ] + list(features[i])
            if wavelength is not None and feature_index_cols:
                for idx in feature_index_cols:
                    row.append(wavelength[int(features[i][idx])])
            if extra_columns:
                for key in extra_columns:
                    row.append(extra_columns[key])
            row += [coef_str, intercept_str]
            writer.writerow(row)


def save_model_report(output_csv, model_type, metrics, params=None):
    """
    Save model-level metrics into a CSV.
    """
    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    params = params or {}

    header = ["model_type"] + list(metrics.keys()) + [f"param_{k}" for k in params.keys()]
    row = [model_type] + [metrics[k] for k in metrics.keys()] + [params[k] for k in params.keys()]

    with output_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerow(row)


# TODO: 之后加上更加丰富的过程图表输出