import numpy as np


def binary_cross_entropy(y_true, y_pred):
    eps = 1e-12
    y_pred = np.clip(y_pred, eps, 1 - eps)
    m = y_true.shape[1]
    loss = -(1 / m) * np.sum(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))
    return loss


def mse(y_true, y_pred):
    return np.mean((y_true - y_pred) ** 2)


def compute_l2_penalty(layers, l2_lambda, m):
    if l2_lambda <= 0:
        return 0.0
    reg = sum(np.sum(layer.W ** 2) for layer in layers)
    return (l2_lambda / (2 * m)) * reg