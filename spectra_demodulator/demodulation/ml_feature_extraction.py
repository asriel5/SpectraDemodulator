import numpy as np
from sklearn.decomposition import FastICA, NMF, PCA, TruncatedSVD
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def _as_2d(spectra):
    spectra = np.asarray(spectra, dtype=float)
    if spectra.ndim != 2:
        raise ValueError("spectra must be a 2D array (n_samples, n_points).")
    return spectra


def pca_features(spectra, n_components=5, random_state=0, scale=True):
    """
    Extract PCA features.
    """
    spectra = _as_2d(spectra)
    if scale:
        model = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("pca", PCA(n_components=n_components, random_state=random_state)),
            ]
        )
    else:
        model = PCA(n_components=n_components, random_state=random_state)
    return model.fit_transform(spectra), model


def ica_features(spectra, n_components=5, random_state=0, scale=True):
    """
    Extract ICA features.
    """
    spectra = _as_2d(spectra)
    if scale:
        model = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("ica", FastICA(n_components=n_components, random_state=random_state)),
            ]
        )
    else:
        model = FastICA(n_components=n_components, random_state=random_state)
    return model.fit_transform(spectra), model


def svd_features(spectra, n_components=5, random_state=0, scale=True):
    """
    Extract TruncatedSVD features.
    """
    spectra = _as_2d(spectra)
    if scale:
        model = Pipeline(
            [
                ("scaler", StandardScaler(with_mean=False)),
                ("svd", TruncatedSVD(n_components=n_components, random_state=random_state)),
            ]
        )
    else:
        model = TruncatedSVD(n_components=n_components, random_state=random_state)
    return model.fit_transform(spectra), model


def nmf_features(spectra, n_components=5, random_state=0, shift_nonneg=True):
    """
    Extract NMF features (requires non-negative spectra).
    """
    spectra = _as_2d(spectra)
    if shift_nonneg:
        min_val = np.min(spectra)
        spectra = spectra - min_val if min_val < 0 else spectra
    model = NMF(n_components=n_components, init="nndsvda", random_state=random_state, max_iter=500)
    return model.fit_transform(spectra), model


def extract_ml_features(spectra, method="pca", params=None, verbose=False):
    """
    Unified ML feature extraction.

    Returns:
    - features
    - model
    - feature_names
    - feature_index_cols (empty for ML)
    """
    if params is None:
        params = {}
    method = method.lower()

    if method == "pca":
        n_components = params.get("n_components", 5)
        random_state = params.get("random_state", 0)
        scale = params.get("scale", True)
        features, model = pca_features(spectra, n_components=n_components, random_state=random_state, scale=scale)
        feature_names = [f"pca_{i}" for i in range(features.shape[1])]
    elif method == "ica":
        n_components = params.get("n_components", 5)
        random_state = params.get("random_state", 0)
        scale = params.get("scale", True)
        features, model = ica_features(spectra, n_components=n_components, random_state=random_state, scale=scale)
        feature_names = [f"ica_{i}" for i in range(features.shape[1])]
    elif method == "svd":
        n_components = params.get("n_components", 5)
        random_state = params.get("random_state", 0)
        scale = params.get("scale", True)
        features, model = svd_features(spectra, n_components=n_components, random_state=random_state, scale=scale)
        feature_names = [f"svd_{i}" for i in range(features.shape[1])]
    elif method == "nmf":
        n_components = params.get("n_components", 5)
        random_state = params.get("random_state", 0)
        shift_nonneg = params.get("shift_nonneg", True)
        features, model = nmf_features(spectra, n_components=n_components, random_state=random_state, shift_nonneg=shift_nonneg)
        feature_names = [f"nmf_{i}" for i in range(features.shape[1])]
    else:
        raise ValueError(f"Unsupported ML feature method: {method}")

    if verbose:
        print(f"[ml] method={method} features shape={features.shape}")

    return features, model, feature_names, []
