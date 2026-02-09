# Adaptive Digital Twin Agents

Develop agents that adapt when their simulated environment becomes inaccurate.

## Overview

A compact, runnable starter implementation of **Adaptive Digital Twin Agents** with a modular
`src/` layout, a training or inference entry point, and unit tests.

## Features

- Clean separation between data, model, and orchestration layers
- Sensible defaults so experiments start quickly
- Tests covering the core logic
- Documented setup and usage

## Tech stack

Python, Bayesian filtering, NumPy, scikit-learn

## Getting started

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

Run the root entry point (`train.py`, `run.py`, `reconstruct.py`, `cli.py`, or
`app.py`) and see module docstrings for details.

## Tests

```bash
pytest -q
```

## License

MIT
