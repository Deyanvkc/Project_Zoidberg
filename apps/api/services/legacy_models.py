import random
import numpy as np
from typing import Any

from src.models.baseline import BaselineModel
from src.models.mlp import MLP, _sigmoid
from src._legacy.math_utils import MathUtils

class BaselineWrapper:
    def __init__(self, input_size: int, **kwargs):
        self.model = BaselineModel()
        self.model.b = 0
        self.model.w = [0.0] * input_size

    def train_step(self, x_batch, y_batch, lr: float) -> float:
        total_loss = 0.0
        for x, y in zip(x_batch, y_batch):
            x_flat = np.array(x).flatten().tolist()
            y_pred = self.model.predict(x_flat)
            loss = self.model._compute_loss(y, y_pred)
            total_loss += loss
            self.model._update_parameters(x_flat, y, y_pred, lr)
        return total_loss / max(len(x_batch), 1)

    def forward(self, inputs, training: bool = False):
        preds = []
        for x in inputs:
            x_flat = np.array(x).flatten().tolist()
            p = self.model.predict(x_flat)
            preds.append([1.0 - p, p])
        return np.array(preds)

    def predict(self, sample):
        x_flat = np.array(sample).flatten().tolist()
        p = self.model.predict(x_flat)
        return np.array([[1.0 - p, p]])


class MLPWrapper:
    def __init__(self, input_size: int, mlp_hidden_size: int = 32, hidden_activation: str = "sigmoid", **kwargs):
        self.model = MLP(neurones=mlp_hidden_size, epochs=1, learning_rate=0.01, hidden_activation=hidden_activation)
        self.model.W2 = [random.uniform(-0.1, 0.1) for _ in range(self.model.neurones)]
        self.model.W1 = [[random.uniform(-0.1, 0.1) for _ in range(input_size)] for _ in range(self.model.neurones)]
        self.model.B1 = [0] * self.model.neurones
        self.model.B2 = 0

    def train_step(self, x_batch, y_batch, lr: float) -> float:
        total_loss = 0.0
        self.model.learning_rate = lr
        for x, y in zip(x_batch, y_batch):
            x_i = np.array(x).flatten().tolist()
            y_true = y
            
            A1 = []
            Z1 = []
            for j in range(self.model.neurones):
                z = sum(x_i[k] * self.model.W1[j][k] for k in range(len(x_i))) + self.model.B1[j]
                Z1.append(z)
                if self.model.hidden_activation == "relu":
                    A1.append(z if z > 0 else 0.0)
                else:
                    A1.append(_sigmoid(z))

            y_pred = MathUtils.predict(A1, self.model.W2, self.model.B2)
            loss = MathUtils.compute_loss(y_true, y_pred)
            total_loss += loss

            dz2 = y_pred - y_true
            self.model.B2 -= self.model.learning_rate * dz2

            for j in range(self.model.neurones):
                if self.model.hidden_activation == "relu":
                    dact = 1.0 if Z1[j] > 0 else 0.0
                else:
                    dact = A1[j] * (1 - A1[j])
                dz1_j = self.model.W2[j] * dz2 * dact
                self.model.B1[j] -= self.model.learning_rate * dz1_j

                for k in range(len(x_i)):
                    self.model.W1[j][k] -= self.model.learning_rate * (dz1_j * x_i[k])
                    
        return total_loss / max(len(x_batch), 1)

    def forward(self, inputs, training: bool = False):
        preds = []
        for x in inputs:
            x_i = np.array(x).flatten().tolist()
            A1 = []
            for j in range(self.model.neurones):
                z = sum(x_i[k] * self.model.W1[j][k] for k in range(len(x_i))) + self.model.B1[j]
                if self.model.hidden_activation == "relu":
                    A1.append(z if z > 0 else 0.0)
                else:
                    A1.append(_sigmoid(z))
            p = MathUtils.predict(A1, self.model.W2, self.model.B2)
            preds.append([1.0 - p, p])
        return np.array(preds)

    def predict(self, sample):
        x_i = np.array(sample).flatten().tolist()
        A1 = []
        for j in range(self.model.neurones):
            z = sum(x_i[k] * self.model.W1[j][k] for k in range(len(x_i))) + self.model.B1[j]
            if self.model.hidden_activation == "relu":
                A1.append(z if z > 0 else 0.0)
            else:
                A1.append(_sigmoid(z))
        p = MathUtils.predict(A1, self.model.W2, self.model.B2)
        return np.array([[1.0 - p, p]])
