import numpy as np


def accuracy_score(y_true, y_pred_prob, threshold=0.5):
    y_pred = (y_pred_prob >= threshold).astype(int)
    return np.mean(y_pred == y_true)


def normalize_features(X):
    mean = np.mean(X, axis=1, keepdims=True)
    std = np.std(X, axis=1, keepdims=True) + 1e-8
    return (X - mean) / std, mean, std


def apply_normalization(X, mean, std):
    return (X - mean) / std