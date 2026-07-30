"""Small feedforward MLP with interchangeable digital and ngspice updates."""

import random
import numpy as np

from analog_optimizer import analog_update_network
from analog_optimizer import analog_update_network_fast


class Network:
    def __init__(self, sizes, optimizer="digital", seed=42):
        if optimizer not in {"digital", "analog"}:
            raise ValueError("optimizer must be 'digital' or 'analog'")

        self.num_layers = len(sizes)
        self.sizes = list(sizes)
        self.optimizer = optimizer

        rng = np.random.default_rng(seed)
        self.biases = [np.zeros((y, 1)) for y in sizes[1:]]
        self.weights = [
            rng.normal(0.0, 1.0 / np.sqrt(x), size=(y, x))
            for x, y in zip(sizes[:-1], sizes[1:])
        ]

    def copy_parameters_from(self, other):
        self.weights = [w.copy() for w in other.weights]
        self.biases = [b.copy() for b in other.biases]

    def feedforward(self, a):
        for b, w in zip(self.biases, self.weights):
            a = sigmoid(np.dot(w, a) + b)
        return a

    def SGD(
        self,
        training_data,
        epochs,
        mini_batch_size,
        eta,
        shuffle=False,
        verbose_every=0,
        test_data=None,
    ):
        training_data = list(training_data)
        n = len(training_data)
        if n == 0:
            raise ValueError("training_data cannot be empty")

        for epoch in range(epochs):
            if shuffle:
                random.shuffle(training_data)

            mini_batches = [
                training_data[k:k + mini_batch_size]
                for k in range(0, n, mini_batch_size)
            ]

            for mini_batch in mini_batches:
                self.update_mini_batch(mini_batch, eta)

            if verbose_every and (
                epoch == 0
                or (epoch + 1) % verbose_every == 0
                or epoch == epochs - 1
            ):
                message = f"Epoch {epoch + 1}/{epochs}"
                if test_data is not None:
                    message += (
                        f" train_accuracy={self.accuracy(training_data):.3f}"
                        f" test_accuracy={self.accuracy(test_data):.3f}"
                    )
                print(message)

    def update_mini_batch(self, mini_batch, eta):
        nabla_b = [np.zeros(b.shape) for b in self.biases]
        nabla_w = [np.zeros(w.shape) for w in self.weights]

        for x, y in mini_batch:
            delta_nabla_b, delta_nabla_w = self.backprop(x, y)
            nabla_b = [
                nb + dnb
                for nb, dnb in zip(nabla_b, delta_nabla_b)
            ]
            nabla_w = [
                nw + dnw
                for nw, dnw in zip(nabla_w, delta_nabla_w)
            ]

        step_size = eta / len(mini_batch)
        updater = (
            analog_update_network
            if self.optimizer == "analog"
            else analog_update_network_fast
        )
        self.weights, self.biases = updater(
            self.weights,
            self.biases,
            nabla_w,
            nabla_b,
            step_size,
        )

    def backprop(self, x, y):
        nabla_b = [np.zeros(b.shape) for b in self.biases]
        nabla_w = [np.zeros(w.shape) for w in self.weights]

        activation = x
        activations = [x]
        zs = []

        for b, w in zip(self.biases, self.weights):
            z = np.dot(w, activation) + b
            zs.append(z)
            activation = sigmoid(z)
            activations.append(activation)

        delta = (activations[-1] - y) * sigmoid_prime(zs[-1])
        nabla_b[-1] = delta
        nabla_w[-1] = np.dot(delta, activations[-2].transpose())

        for layer in range(2, self.num_layers):
            z = zs[-layer]
            delta = (
                np.dot(self.weights[-layer + 1].transpose(), delta)
                * sigmoid_prime(z)
            )
            nabla_b[-layer] = delta
            nabla_w[-layer] = np.dot(
                delta,
                activations[-layer - 1].transpose(),
            )

        return nabla_b, nabla_w

    def accuracy(self, data):
        if not data:
            return 0.0
        correct = sum(
            int(np.argmax(self.feedforward(x)) == np.argmax(y))
            for x, y in data
        )
        return correct / len(data)

    def outputs(self, data):
        return np.asarray([
            self.feedforward(x).reshape(-1)
            for x, _ in data
        ])


def sigmoid(z):
    z = np.clip(z, -500, 500)
    return 1.0 / (1.0 + np.exp(-z))


def sigmoid_prime(z):
    value = sigmoid(z)
    return value * (1.0 - value)
