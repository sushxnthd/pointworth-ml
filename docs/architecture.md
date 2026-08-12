# Architecture

```mermaid
flowchart LR
    T[Training points] --> D[Distances to validation point]
    V[Validation points] --> D
    D --> N[Sorted neighbor order]
    N --> R[Exact kNN-Shapley recurrence]
    R --> A[Average across validation set]
    A --> Q[Point values + ranking]
```

The implementation is model-free after choosing the kNN utility: no estimator retraining occurs inside the valuation loop.
