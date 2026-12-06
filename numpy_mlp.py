"""A small neural network for binary classification, written from scratch with NumPy.

One ReLU hidden layer and a sigmoid output, trained on binary cross-entropy plus an L2 penalty
by mini-batch gradient descent with momentum. It follows the scikit-learn estimator API, so it
can sit in a Pipeline and be tuned with GridSearchCV like the library models.
"""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.class_weight import compute_sample_weight


def sigmoid(z):
    return 0.5 * (1 + np.tanh(0.5 * z))  # equal to 1 / (1 + e^-z), but can't overflow


class NumpyMLP(ClassifierMixin, BaseEstimator):
    def __init__(self, hidden=32, lr=0.03, alpha=1e-4, epochs=200, batch_size=64, momentum=0.9,
                 class_weight=None, random_state=0):
        self.hidden = hidden              # units in the hidden layer
        self.lr = lr                      # learning rate
        self.alpha = alpha                # L2 penalty on the weights (not the biases)
        self.epochs = epochs              # passes over the training data
        self.batch_size = batch_size
        self.momentum = momentum
        self.class_weight = class_weight  # None or "balanced", applied as per-row loss weights
        self.random_state = random_state

    def init_params(self, n_features, rng):
        # He initialisation suits ReLU units; biases start at zero.
        self.params_ = {
            "W1": rng.normal(0, np.sqrt(2 / n_features), (n_features, self.hidden)),
            "b1": np.zeros(self.hidden),
            "W2": rng.normal(0, np.sqrt(1 / self.hidden), self.hidden),
            "b2": np.zeros(1),
        }

    def _forward(self, X):
        p = self.params_
        z1 = X @ p["W1"] + p["b1"]
        h = np.maximum(z1, 0)
        return z1, h, h @ p["W2"] + p["b2"]  # the last value is the output logit

    def loss_and_grads(self, X, y, w):
        """Weighted mean cross-entropy plus the L2 penalty, and its gradient for every parameter."""
        p = self.params_
        z1, h, z2 = self._forward(X)
        n = len(y)
        # Cross-entropy of sigmoid(z) is log(1 + e^z) - y z; logaddexp keeps it stable for large |z|.
        loss = np.sum(w * (np.logaddexp(0, z2) - y * z2)) / n
        loss += 0.5 * self.alpha * (np.sum(p["W1"] ** 2) + np.sum(p["W2"] ** 2))

        # Backpropagation: output layer first, then back through the ReLU.
        dz2 = w * (sigmoid(z2) - y) / n
        dz1 = np.outer(dz2, p["W2"]) * (z1 > 0)
        grads = {
            "W1": X.T @ dz1 + self.alpha * p["W1"],
            "b1": dz1.sum(axis=0),
            "W2": h.T @ dz2 + self.alpha * p["W2"],
            "b2": np.array([dz2.sum()]),
        }
        return loss, grads

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        self.n_features_in_ = X.shape[1]
        y = (y == self.classes_[1]).astype(float)
        w = compute_sample_weight(self.class_weight, y)  # all ones when class_weight is None

        rng = np.random.default_rng(self.random_state)
        self.init_params(X.shape[1], rng)
        velocity = {k: np.zeros_like(v) for k, v in self.params_.items()}
        self.loss_curve_ = []  # mean training loss in each epoch
        for _ in range(self.epochs):
            order = rng.permutation(len(X))
            total = 0.0
            for start in range(0, len(X), self.batch_size):
                batch = order[start:start + self.batch_size]
                loss, grads = self.loss_and_grads(X[batch], y[batch], w[batch])
                for k in self.params_:
                    velocity[k] = self.momentum * velocity[k] - self.lr * grads[k]
                    self.params_[k] += velocity[k]
                total += loss * len(batch)
            self.loss_curve_.append(total / len(X))
        return self

    def predict_proba(self, X):
        p1 = sigmoid(self._forward(np.asarray(X, dtype=float))[2])
        return np.column_stack([1 - p1, p1])

    def predict(self, X):
        return self.classes_[(self.predict_proba(X)[:, 1] >= 0.5).astype(int)]
