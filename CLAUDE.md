# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Afnio is a framework for automatic prompt and hyperparameter optimization for AI systems using Language Models. It implements Textual Gradient Descent (TGD) — gradients expressed as natural language feedback rather than numerical values. The backward pass runs on Tellurio servers via WebSocket; the local client maintains the computation graph and orchestrates optimization.

## Commands

```bash
# Install
pip install .
pip install .[testing]

# Test
pytest tests/
pytest tests/path/to/test_file.py            # single file
pytest tests/path/to/test_file.py::test_name  # single test

# Format & lint
black .
flake8 .

# Docs (requires Python 3.12, from docs/ directory)
cd docs && make serve       # live reload at http://127.0.0.1:8000
cd docs && make serve-all   # full rebuild with notebook conversion
```

Tests require `TEST_ACCOUNT_API_KEY` and `OPENAI_API_KEY` in `.env` (copy from `.env.sample`). CI runs pytest with `--maxfail=1 --disable-warnings` on Python 3.9.

## Architecture

**Variable** (`_variable.py`) is the foundational type. Variables track data, a semantic `role` description, gradients, and their position in the computation graph via `grad_fn`. **Parameter** (`cognitive/parameter.py`) subclasses Variable for trainable values that Modules automatically collect.

**autodiff/** implements the computation graph. `Node` and `GradientEdge` in `graph.py` define graph structure. Operations in `basic_ops.py` (Add, Sum, Split) and `lm_ops.py` wrap LM calls. Evaluators (`ExactMatch`, `LMJudge`, `Deterministic`) compute loss. `backward()` traverses the graph to generate textual gradients server-side.

**cognitive/modules/** provides a PyTorch-like Module API. `Module` (`module.py`) is the base class supporting `parameters()`, `state_dict()`/`load_state_dict()`, and nested module composition. Concrete modules: `ChatCompletion`, `Add`, `Sum`, `Split`, and evaluator modules.

**models/** handles LM provider integrations. `openai.py` is the primary provider. Model metadata and pricing live in `model_prices.json`.

**optim/** contains optimizers. `TGD` (Textual Gradient Descent) supports momentum by averaging recent textual gradients.

**trainer/** orchestrates the training loop with `training_step()`, `validation_step()`, and `test_step()` phases, plus checkpoint and cost tracking.

**tellurio/** integrates with Tellurio Studio: HTTP client, WebSocket client for real-time Variable/Model/Optimizer sync, registries (`_variable_registry.py`, `_optimizer_registry.py`, etc.), authentication, and CLI (`afnio login`). A background event loop thread handles async operations without blocking user code.

## Code Style

- PEP 8 with 88-char line length (Black), linted with Flake8
- Google-style docstrings
- Imports grouped: stdlib, third-party, local (one blank line between groups)
- Private modules prefixed with `_` (e.g., `_variable.py`)
- `__all__` lists with assertion that the list is sorted
- `TYPE_CHECKING` guards for circular import prevention
- Python 3.9+ compatibility required
