# pointworth-ml

[![CI](https://img.shields.io/github/actions/workflow/status/sushxnthd/pointworth-ml/ci.yml?branch=main&label=CI)](.github/workflows/ci.yml) [![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB)](pyproject.toml) [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

[**Live demo →**](https://sushxnthd.github.io/pointworth-ml/) · [Architecture](docs/architecture.md) · [Benchmark](benchmarks/results.json)

`pointworth` assigns a validation-set utility value to every training example using the exact recurrence for **kNN-Shapley** classification.

```bash
pip install -e .
python examples/make_example.py
pointworth examples/valuation.npz --k 5
```

## Why this algorithm

Naive leave-one-out retraining is expensive and noisy. For k-nearest-neighbor classification, Shapley values can be computed exactly from the neighbor ordering for each validation point, avoiding combinatorial subset enumeration.

```python
from pointworth import knn_shapley

values = knn_shapley(X_train, y_train, X_val, y_val, k=5)
low_value = values.argsort()[:20]
```

Values can be negative: a training point may make validation behavior worse.

## Benchmark

`python benchmarks/run.py` creates two clean clusters, flips a known subset of training labels, and measures how concentrated those corrupted points are in the bottom-valued tail.

## Scope

The value is specific to the supplied validation set, distance geometry, labels, and `k`. It should not be treated as an intrinsic price of a datum.

## Roadmap

- batched distance backends
- cosine-distance support
- class-conditional valuation summaries
- approximate large-N mode

MIT licensed.
