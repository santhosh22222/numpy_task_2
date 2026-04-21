import numpy as np


def generate_linear_data(samples=500, seed=42):
    np.random.seed(seed)
    X = np.random.randn(2, samples)
    y = ((X[0] + 2 * X[1]) > 0).astype(int).reshape(1, -1)
    return X, y


def generate_xor_data(samples=1000, noise=0.2, seed=42):
    np.random.seed(seed)
    X = np.random.randn(2, samples)
    y = ((X[0] > 0) ^ (X[1] > 0)).astype(int).reshape(1, -1)
    X += noise * np.random.randn(2, samples)
    return X, y


def generate_spiral_data(points_per_class=500, noise=0.2, seed=42):
    np.random.seed(seed)
    n = points_per_class
    X = np.zeros((2, 2 * n))
    y = np.zeros((1, 2 * n), dtype=int)

    for class_ix in range(2):
        ix = range(n * class_ix, n * (class_ix + 1))
        r = np.linspace(0.0, 1, n)
        t = np.linspace(class_ix * np.pi, (class_ix + 2) * np.pi, n) + np.random.randn(n) * noise
        X[0, ix] = r * np.sin(t)
        X[1, ix] = r * np.cos(t)
        y[0, ix] = class_ix

    return X, y


def train_test_split(X, y, test_ratio=0.2, seed=42):
    np.random.seed(seed)
    m = X.shape[1]
    idx = np.random.permutation(m)
    test_size = int(m * test_ratio)
    test_idx = idx[:test_size]
    train_idx = idx[test_size:]
    return X[:, train_idx], X[:, test_idx], y[:, train_idx], y[:, test_idx]