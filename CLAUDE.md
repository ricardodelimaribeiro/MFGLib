# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

MFGLib is a Python library for solving Nash equilibria in mean-field games (MFGs). It provides algorithm implementations, pre-built environments, and a hyperparameter tuning interface. Built with PyTorch tensors, Optuna for tuning, and OSQP for quadratic programming.

## Common Commands

```bash
# Setup
poetry install                    # Install dependencies
poetry install --with doc         # Include docs dependencies

# Testing
poetry run pytest                 # Run all tests
poetry run pytest -x --durations 5  # Run tests (fail-fast, show slowest)
poetry run pytest tests/test_algorithms.py  # Run a single test file
poetry run pytest tests/test_algorithms.py -k "test_name"  # Run a specific test

# Linting & Formatting (all run from project root)
poetry run black .                # Format code
poetry run isort .                # Sort imports
poetry run ruff check mfglib tests  # Lint (docstrings + unused imports)
poetry run mypy --python-version 3.11  # Type check (also run for 3.12, 3.13)

# Docs
poetry run sphinx-autobuild docs/source docs/build  # Serve docs locally

# Changelog (for PRs with noteworthy changes)
poetry run towncrier create -c "description" {issue}.{type}.md
# type: security | removed | deprecated | added | changed | fixed
# issue: GitHub issue number, or +unique-id if no issue exists
```

## Architecture

### Core Abstractions

**Environment** (`mfglib/env/environment.py`): Defines an MFG with time horizon `T`, state space `S` (tuple shape), action space `A` (tuple shape), initial distribution `mu0`, reward bound `r_max`, and Protocol-based `reward_fn`/`transition_fn` callables. Has class methods for 11 pre-built environments (e.g., `Environment.rock_paper_scissors()`), defined in `mfglib/env/examples/`.

**Algorithm** (`mfglib/alg/abc.py`): Abstract base class. `solve()` returns `(policies, exploitabilities, runtimes)`. Supports `save()`/`load()` serialization, `tune()` via Optuna, and `from_study()` to load tuned params. The `Iterative[StateT]` generic subclass provides the iterative pattern with `init_state()`/`step_next_state()` hooks.

**Five algorithms** in `mfglib/alg/`: `FictitiousPlay`, `PriorDescent`, `OnlineMirrorDescent`, `MFOMO`, `OccupationMeasureInclusion`.

**Policy** (`mfglib/policy.py`): Lazy-evaluated policy wrapping a generator function. Shape `(T+1, *S, *A)`. Materialized via `build()`. Constructors: `Policy()`, `Policy.stationary()`, `Policy.uniform()`, `Policy.greedy(L)`.

**Scoring** (`mfglib/scoring.py`): `exploitability_score()` measures distance from Nash equilibrium.

**Tuning** (`mfglib/tuning.py`): Metric protocol with implementations like `FailureRate`, `GeometricMean`, `MeanExploitability` for Optuna-based hyperparameter search.

### Key conversions (`mfglib/utils.py`)
- `mean_field_from_policy()`: policy -> mean-field distribution
- `policy_from_mean_field()`: mean-field -> policy

### Data flow
Environment + Algorithm -> `solve()` -> list of Policy objects (one per iteration) + exploitability scores + runtimes. Q-functions (`mfglib/alg/q_fn.py`) compute optimal value functions used internally by algorithms.

## Code Conventions

- **Python 3.11+** required (osqp wheel constraint, currently <3.14)
- **Strict mypy** with `ignore_missing_imports` for `osqp` and `scipy`
- **NumPy docstring convention** enforced by ruff
- **Ruff rules**: `D` (docstrings) + `F401` (unused imports); docstrings not enforced in test files
- **black** + **isort** (black-compatible profile) for formatting
- Warnings treated as errors in pytest (`filterwarnings = "error"`)
- CI runs lint + mypy (3 Python versions) + test matrix (3 OS x 3 Python versions)
