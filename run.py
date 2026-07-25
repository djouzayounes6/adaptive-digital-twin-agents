"""Run an adaptive twin through a drifting environment."""
import numpy as np

from src.adaptation import AdaptiveTwinAgent


def main(steps=200):
    agent = AdaptiveTwinAgent()
    truth = np.array([0.0, 0.0])
    for step in range(steps):
        truth = truth + np.array([0.1, 0.02]) + np.random.normal(0, 0.05, 2)
        agent.observe(truth)
    print(f"adaptations triggered: {agent.adaptations}")


if __name__ == "__main__":
    main()
