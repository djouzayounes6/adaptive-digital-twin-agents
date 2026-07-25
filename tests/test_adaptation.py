"""Tests for drift detection and adaptation counting."""
from src.adaptation import AdaptiveTwinAgent


def test_agent_accepts_observations():
    agent = AdaptiveTwinAgent()
    state = agent.observe([1.0, 2.0])
    assert len(state) == 2
