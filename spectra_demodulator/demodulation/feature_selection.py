import numpy as np


def select_features_by_correlation(features, labels, top_k=5):
    """
    Select top-k features by absolute Pearson correlation with labels.
    """
    features = np.asarray(features, dtype=float)
    labels = np.asarray(labels, dtype=float)
    if features.ndim != 2:
        raise ValueError("features must be 2D.")
    if labels.ndim != 1:
        labels = labels.reshape(-1)

    corrs = []
    for i in range(features.shape[1]):
        x = features[:, i]
        if np.all(x == x[0]):
            corrs.append(0.0)
            continue
        corr = np.corrcoef(x, labels)[0, 1]
        corrs.append(0.0 if np.isnan(corr) else float(abs(corr)))

    idx = np.argsort(corrs)[::-1]
    top_k = min(top_k, features.shape[1])
    selected_idx = idx[:top_k]
    return selected_idx, [corrs[i] for i in selected_idx]
