import numpy as np


class Dense:
    def __init__(self, input_size, output_size, initialization="he"):
        if initialization == "he":
            scale = np.sqrt(2.0 / input_size)
        elif initialization == "xavier":
            scale = np.sqrt(1.0 / input_size)
        else:
            scale = 0.01
        self.W = np.random.randn(output_size, input_size) * scale
        self.b = np.zeros((output_size, 1))
        self.X = None
        self.dW = None
        self.db = None

    def forward(self, X):
        self.X = X
        return np.dot(self.W, X) + self.b

    def backward(self, dZ, l2_lambda=0.0):
        m = self.X.shape[1]
        self.dW = (1 / m) * np.dot(dZ, self.X.T) + (l2_lambda / m) * self.W
        self.db = (1 / m) * np.sum(dZ, axis=1, keepdims=True)
        dX = np.dot(self.W.T, dZ)
        return dX

    def update(self, lr):
        self.W -= lr * self.dW
        self.b -= lr * self.db


class Dropout:
    def __init__(self, keep_prob=1.0):
        self.keep_prob = keep_prob
        self.mask = None

    def forward(self, A, training=True):
        if not training or self.keep_prob >= 1.0:
            return A
        self.mask = (np.random.rand(*A.shape) < self.keep_prob).astype(float)
        return (A * self.mask) / self.keep_prob

    def backward(self, dA):
        if self.keep_prob >= 1.0 or self.mask is None:
            return dA
        return (dA * self.mask) / self.keep_prob