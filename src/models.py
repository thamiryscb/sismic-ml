import numpy as np
from sklearn.preprocessing import StandardScaler


def fit_feature_scaler(X, feature_names):
    """Fit on training data, giving the circular coordinates a shared scale."""
    scaler = StandardScaler().fit(X)
    if {"Seno da fase", "Cosseno da fase"}.issubset(feature_names):
        indices = [feature_names.index(name) for name in ("Seno da fase", "Cosseno da fase")]
        scale = np.sqrt(scaler.var_[indices].mean())
        scaler.scale_[indices] = scale if scale > 0 else 1.0
    return scaler
