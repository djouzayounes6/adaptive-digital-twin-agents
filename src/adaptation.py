"""Adapt the twin model when the simulator diverges from reality."""
from .drift import DriftDetector
from .twin import DigitalTwin


class AdaptiveTwinAgent:
    def __init__(self):
        self.twin = DigitalTwin()
        self.drift = DriftDetector()
        self.adaptations = 0

    def observe(self, real_state):
        predicted = self.twin.predict()
        drifting = self.drift.update(predicted, real_state)
        if drifting:
            self.twin.transition *= 0.95
            self.twin.process_noise *= 1.1
            self.adaptations += 1
        return self.twin.assimilate(real_state, trust=0.3 if drifting else 0.8)
