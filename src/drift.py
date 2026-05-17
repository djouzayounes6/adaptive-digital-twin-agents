"""Detect simulation drift between twin predictions and real observations."""
import numpy as np


class DriftDetector:
    def __init__(self, threshold=0.3, window=10):
        self.threshold = threshold
        self.window = window
        self.errors = []

    def update(self, predicted, observed):
        error = float(np.linalg.norm(np.asarray(predicted) - np.asarray(observed)))
        self.errors.append(error)
        self.errors = self.errors[-self.window:]
        return self.is_drifting()

    def is_drifting(self):
        return len(self.errors) == self.window and np.mean(self.errors) > self.threshold
