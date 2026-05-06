import matplotlib.pyplot as plt
import numpy as np


def plot_spectral_features_vs_parameters(features, parameters, feature_name="Spectral Feature", parameter_name="Parameter"):
    """
    Scatter plot: features vs parameters.
    """
    plt.figure(figsize=(8, 6))
    plt.scatter(features, parameters, color="b", alpha=0.7, edgecolors="k")
    plt.xlabel(feature_name)
    plt.ylabel(parameter_name)
    plt.title(f"{feature_name} vs {parameter_name}")
    plt.grid(True)
    plt.show()


def plot_spectrum(spectrum, title="Spectrum", xlabel="Wavelength", ylabel="Intensity"):
    """
    Plot a single spectrum curve.
    """
    plt.figure(figsize=(10, 6))
    plt.plot(spectrum, color="g", linewidth=1.5)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(True)
    plt.show()


def plot_actual_vs_predicted(actual, predicted, parameter_name="Parameter"):
    """
    Plot actual vs predicted values.
    """
    plt.figure(figsize=(8, 6))
    plt.scatter(actual, predicted, color="r", alpha=0.7, edgecolors="k")
    plt.plot([min(actual), max(actual)], [min(actual), max(actual)], color="k", linestyle="--", label="Perfect")
    plt.xlabel(f"Actual {parameter_name}")
    plt.ylabel(f"Predicted {parameter_name}")
    plt.title(f"Actual vs Predicted {parameter_name}")
    plt.legend()
    plt.grid(True)
    plt.show()


def plot_error_distribution(actual, predicted, parameter_name="Parameter"):
    """
    Plot error distribution histogram.
    """
    errors = actual - predicted
    plt.figure(figsize=(8, 6))
    plt.hist(errors, bins=30, color="purple", edgecolor="k", alpha=0.7)
    plt.xlabel(f"Error in {parameter_name}")
    plt.ylabel("Frequency")
    plt.title(f"Error Distribution for {parameter_name}")
    plt.grid(True)
    plt.show()
