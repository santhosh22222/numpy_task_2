import numpy as np
import matplotlib.pyplot as plt
from generate_data import generate_xor_data, train_test_split
from model import NeuralNetwork
from utils import normalize_features, apply_normalization, accuracy_score


def plot_training(history):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(history["loss"], color="crimson")
    axes[0].set_title("Training Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")

    axes[1].plot(history["accuracy"], color="teal")
    axes[1].set_title("Training Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    plt.tight_layout()
    plt.show()


def plot_decision_boundary(model, X, y, title="Decision Boundary"):
    x_min, x_max = X[0, :].min() - 1, X[0, :].max() + 1
    y_min, y_max = X[1, :].min() - 1, X[1, :].max() + 1
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 300), np.linspace(y_min, y_max, 300))
    grid = np.c_[xx.ravel(), yy.ravel()].T
    preds = model.predict(grid).reshape(xx.shape)

    plt.figure(figsize=(7, 6))
    plt.contourf(xx, yy, preds, levels=50, cmap="RdBu", alpha=0.6)
    plt.scatter(X[0, :], X[1, :], c=y.flatten(), cmap="RdBu", edgecolors="k", s=20)
    plt.title(title)
    plt.xlabel("Feature 1")
    plt.ylabel("Feature 2")
    plt.show()


def main():
    np.random.seed(42)
    X, y = generate_xor_data(samples=1200, noise=0.15)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_ratio=0.2)

    X_train, mean, std = normalize_features(X_train)
    X_test = apply_normalization(X_test, mean, std)

    model = NeuralNetwork(
        layer_sizes=[2, 16, 16, 8, 1],
        hidden_activation="relu",
        output_activation="sigmoid",
        dropout_keep_prob=0.9,
        l2_lambda=0.001,
    )

    history = model.train(X_train, y_train, epochs=4000, lr=0.05, print_every=400)

    train_pred = model.predict(X_train)
    test_pred = model.predict(X_test)

    train_acc = accuracy_score(y_train, train_pred)
    test_acc = accuracy_score(y_test, test_pred)

    print(f"\nFinal Train Accuracy: {train_acc:.4f}")
    print(f"Final Test Accuracy:  {test_acc:.4f}")

    plot_training(history)
    plot_decision_boundary(model, X_train, y_train, title="NumPy Neural Network on XOR Data")


if __name__ == "__main__":
    main()