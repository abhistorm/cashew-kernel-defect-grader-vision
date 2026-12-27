"""Multilayer perceptron grader written from scratch in NumPy.

Standardisation, He initialisation, ReLU hidden layers, softmax
cross-entropy, Adam optimiser, mini-batch training, L2 weight decay.
No scikit-learn / PyTorch.
"""
from __future__ import annotations

import numpy as np


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


class MLPGrader:
    def __init__(self, n_features: int, n_classes: int = 5,
                 hidden: tuple[int, ...] = (64, 32), seed: int = 7,
                 lr: float = 3e-3, weight_decay: float = 1e-4):
        rng = np.random.default_rng(seed)
        sizes = [n_features, *hidden, n_classes]
        self.weights: list[np.ndarray] = []
        self.biases: list[np.ndarray] = []
        for fan_in, fan_out in zip(sizes[:-1], sizes[1:]):
            self.weights.append(
                rng.normal(0, np.sqrt(2.0 / fan_in), (fan_in, fan_out)))
            self.biases.append(np.zeros(fan_out))
        self.lr = lr
        self.weight_decay = weight_decay
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None
        self.history_: list[float] = []

    # -- forward ---------------------------------------------------------
    def _forward(self, x: np.ndarray):
        activations = [x]
        pre: list[np.ndarray] = []
        h = x
        for w, b in zip(self.weights[:-1], self.biases[:-1]):
            z = h @ w + b
            pre.append(z)
            h = np.maximum(z, 0.0)
            activations.append(h)
        logits = h @ self.weights[-1] + self.biases[-1]
        return logits, activations, pre

    def _standardise(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean_) / self.std_

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        logits, _, _ = self._forward(self._standardise(np.atleast_2d(x)))
        return softmax(logits)

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_proba(x), axis=1)

    # -- training --------------------------------------------------------
    def fit(self, x: np.ndarray, y: np.ndarray, epochs: int = 60,
            batch_size: int = 64, seed: int = 11,
            class_weights: np.ndarray | None = None) -> "MLPGrader":
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=int)
        self.mean_ = x.mean(axis=0)
        self.std_ = x.std(axis=0)
        self.std_[self.std_ < 1e-8] = 1.0
        xs = self._standardise(x)
        n, n_classes = len(x), self.weights[-1].shape[1]
        one_hot = np.zeros((n, n_classes))
        one_hot[np.arange(n), y] = 1.0
        sample_w = (np.ones(n) if class_weights is None
                    else class_weights[y].astype(np.float64))
        rng = np.random.default_rng(seed)

        # Adam state.
        m_w = [np.zeros_like(w) for w in self.weights]
        v_w = [np.zeros_like(w) for w in self.weights]
        m_b = [np.zeros_like(b) for b in self.biases]
        v_b = [np.zeros_like(b) for b in self.biases]
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        step = 0
        self.history_ = []
        for _epoch in range(epochs):
            order = rng.permutation(n)
            epoch_loss, seen = 0.0, 0
            for start in range(0, n, batch_size):
                idx = order[start:start + batch_size]
                xb, yb, wb = xs[idx], one_hot[idx], sample_w[idx]
                logits, acts, pre = self._forward(xb)
                probs = softmax(logits)
                epoch_loss += float(
                    -(wb * np.log(np.maximum(probs[np.arange(len(idx)), y[idx]], 1e-12))).sum())
                seen += len(idx)
                # Backprop.
                delta = (probs - yb) * wb[:, None] / max(wb.sum(), 1e-9)
                grads_w: list[np.ndarray] = [np.zeros_like(w) for w in self.weights]
                grads_b: list[np.ndarray] = [np.zeros_like(b) for b in self.biases]
                for layer in range(len(self.weights) - 1, -1, -1):
                    grads_w[layer] = acts[layer].T @ delta + self.weight_decay * self.weights[layer]
                    grads_b[layer] = delta.sum(axis=0)
                    if layer > 0:
                        delta = (delta @ self.weights[layer].T) * (pre[layer - 1] > 0)
                step += 1
                for i in range(len(self.weights)):
                    m_w[i] = beta1 * m_w[i] + (1 - beta1) * grads_w[i]
                    v_w[i] = beta2 * v_w[i] + (1 - beta2) * grads_w[i] ** 2
                    m_b[i] = beta1 * m_b[i] + (1 - beta1) * grads_b[i]
                    v_b[i] = beta2 * v_b[i] + (1 - beta2) * grads_b[i] ** 2
                    bc1 = 1 - beta1 ** step
                    bc2 = 1 - beta2 ** step
                    self.weights[i] -= self.lr * (m_w[i] / bc1) / (np.sqrt(v_w[i] / bc2) + eps)
                    self.biases[i] -= self.lr * (m_b[i] / bc1) / (np.sqrt(v_b[i] / bc2) + eps)
            self.history_.append(epoch_loss / max(seen, 1))
        return self


def class_weights(y: np.ndarray, n_classes: int) -> np.ndarray:
    counts = np.bincount(y, minlength=n_classes).astype(np.float64)
    counts[counts == 0] = 1.0
    return len(y) / (n_classes * counts)
