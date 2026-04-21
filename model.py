import numpy as np
from activation import relu, relu_derivative, sigmoid, sigmoid_derivative_from_output, tanh, tanh_derivative
from layers import Dense, Dropout
from losses import binary_cross_entropy, compute_l2_penalty


class NeuralNetwork:
    def __init__(self, layer_sizes, hidden_activation="relu", output_activation="sigmoid", dropout_keep_prob=1.0, l2_lambda=0.0):
        self.layers = []
        self.dropouts = []
        self.hidden_activation_name = hidden_activation
        self.output_activation_name = output_activation
        self.l2_lambda = l2_lambda
        self.cache_Z = []
        self.cache_A = []

        for i in range(len(layer_sizes) - 1):
            init = "he" if i < len(layer_sizes) - 2 and hidden_activation == "relu" else "xavier"
            self.layers.append(Dense(layer_sizes[i], layer_sizes[i + 1], initialization=init))
            if i < len(layer_sizes) - 2:
                self.dropouts.append(Dropout(dropout_keep_prob))

    def _hidden_activation(self, Z):
        if self.hidden_activation_name == "relu":
            return relu(Z)
        if self.hidden_activation_name == "tanh":
            return tanh(Z)
        raise ValueError("Unsupported hidden activation")

    def _hidden_derivative(self, Z):
        if self.hidden_activation_name == "relu":
            return relu_derivative(Z)
        if self.hidden_activation_name == "tanh":
            return tanh_derivative(Z)
        raise ValueError("Unsupported hidden activation")

    def forward(self, X, training=True):
        A = X
        self.cache_A = [X]
        self.cache_Z = []

        for i, layer in enumerate(self.layers[:-1]):
            Z = layer.forward(A)
            A = self._hidden_activation(Z)
            A = self.dropouts[i].forward(A, training=training)
            self.cache_Z.append(Z)
            self.cache_A.append(A)

        ZL = self.layers[-1].forward(A)
        AL = sigmoid(ZL)
        self.cache_Z.append(ZL)
        self.cache_A.append(AL)
        return AL

    def compute_loss(self, y_true, y_pred):
        m = y_true.shape[1]
        return binary_cross_entropy(y_true, y_pred) + compute_l2_penalty(self.layers, self.l2_lambda, m)

    def backward(self, y_true, y_pred, lr):
        dA = -(np.divide(y_true, y_pred + 1e-12) - np.divide(1 - y_true, 1 - y_pred + 1e-12))
        dZ = dA * sigmoid_derivative_from_output(y_pred)
        dX = self.layers[-1].backward(dZ, self.l2_lambda)
        self.layers[-1].update(lr)

        for i in reversed(range(len(self.layers) - 1)):
            dX = self.dropouts[i].backward(dX)
            dZ = dX * self._hidden_derivative(self.cache_Z[i])
            dX = self.layers[i].backward(dZ, self.l2_lambda)
            self.layers[i].update(lr)

    def train(self, X, y, epochs=5000, lr=0.05, print_every=500):
        history = {"loss": [], "accuracy": []}
        for epoch in range(1, epochs + 1):
            y_pred = self.forward(X, training=True)
            loss = self.compute_loss(y, y_pred)
            acc = np.mean((y_pred >= 0.5) == y)
            self.backward(y, y_pred, lr)
            history["loss"].append(float(loss))
            history["accuracy"].append(float(acc))
            if epoch % print_every == 0 or epoch == 1:
                print(f"Epoch {epoch}/{epochs} | Loss: {loss:.6f} | Accuracy: {acc:.4f}")
        return history

    def predict(self, X):
        return self.forward(X, training=False)