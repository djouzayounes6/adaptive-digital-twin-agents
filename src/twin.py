"""Digital twin that mirrors a physical system with a learned dynamics model."""
import numpy as np


class DigitalTwin:
    def __init__(self, transition=None, process_noise=0.05):
        self.transition = np.eye(2) if transition is None else transition
        self.process_noise = process_noise
        self.state = np.zeros(2, dtype="float32")

    def predict(self):
        self.state = self.transition @ self.state
        return self.state.copy()

    def assimilate(self, observation, trust=1.0):
        residual = np.asarray(observation, dtype="float32") - self.state
        self.state = self.state + trust * 0.5 * residual
        return self.state.copy()
