from .io.csv_reader import read_spectra_data, save_processed_data
from .io.file_scanner import scan_spectrum_files
from .io.label_mapper import build_label_map, load_label_table, map_files_to_labels, normalize_key, numeric_key
from .io.spectrum_reader import read_single_spectrum_file, read_spectra_file
from .io.flexible_reader import load_dataset_flexible, read_spectra_flexible, save_spectra_labels_csv
from .preprocessing.preprocessing import preprocess_spectra
from .demodulation.demodulation import extract_features
from .demodulation.feature_selection import select_features_by_correlation
from .demodulation.traditional_feature_extraction import extract_traditional_features
from .demodulation.ml_feature_extraction import extract_ml_features, ica_features, pca_features
from .demodulation.ri_demodulation import evaluate_model, linear_regression, map_features_to_labels, polynomial_regression
from .demodulation.modeling import evaluate_regression_model, fit_regression_model
from .analysis.performance import analyze_performance
from .pipeline.offline_pipeline import OfflinePipeline, apply_preprocessing_chain, load_dataset, run_offline_pipeline
from .preprocessing.baseline_correction import subtract_baseline
from .preprocessing.cleaning import clean_spectra
from .preprocessing.normalization import normalize_spectra
from .visualization.report import save_basic_report, save_feature_report
from .utils.analysis import cross_validation, k_fold_cross_validation
from .utils.plot_spectra import (
    plot_actual_vs_predicted,
    plot_error_distribution,
    plot_spectral_features_vs_parameters,
    plot_spectrum,
)
from .utils.wavelength import map_indices_to_wavelength
from .plugins import (
    CustomDemodulator,
    FunctionDemodulator,
    PipelineContext,
    DebugRecorder,
    register_demodulator,
    get_demodulator,
    list_demodulators,
    validate_inputs,
)

__all__ = [
    "read_spectra_data",
    "save_processed_data",
    "scan_spectrum_files",
    "load_label_table",
    "build_label_map",
    "map_files_to_labels",
    "normalize_key",
    "numeric_key",
    "read_single_spectrum_file",
    "read_spectra_file",
    "read_spectra_flexible",
    "load_dataset_flexible",
    "save_spectra_labels_csv",
    "preprocess_spectra",
    "extract_features",
    "extract_traditional_features",
    "select_features_by_correlation",
    "extract_ml_features",
    "pca_features",
    "ica_features",
    "linear_regression",
    "polynomial_regression",
    "evaluate_model",
    "map_features_to_labels",
    "fit_regression_model",
    "evaluate_regression_model",
    "load_dataset",
    "run_offline_pipeline",
    "apply_preprocessing_chain",
    "OfflinePipeline",
    "subtract_baseline",
    "clean_spectra",
    "normalize_spectra",
    "analyze_performance",
    "save_basic_report",
    "save_feature_report",
    "cross_validation",
    "k_fold_cross_validation",
    "plot_spectral_features_vs_parameters",
    "plot_spectrum",
    "plot_actual_vs_predicted",
    "plot_error_distribution",
    "map_indices_to_wavelength",
    "CustomDemodulator",
    "FunctionDemodulator",
    "PipelineContext",
    "DebugRecorder",
    "register_demodulator",
    "get_demodulator",
    "list_demodulators",
    "validate_inputs",
]

__version__ = "0.2.6"
