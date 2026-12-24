# Architecture

```mermaid
flowchart LR
  Raw[Local licensed CSVs or marked fixture] --> Validate[Schema and fingerprint validation]
  Validate --> Graph[Directed Elliptic snapshots]
  Graph --> Fit[Chronological preprocessing and model training]
  Fit --> Record[Checkpoint and experiment artifacts]
  Record --> Serve[FastAPI inference and model evidence]
  Graph --> Serve
  Serve --> Console[React investigation console]
  Console --> Review[SQLite human review records]
  Record --> Replay[Local snapshot replay]
  Graph --> Delay[Delayed-label policy evaluation]
  Delay --> Decisions[Promotion comparison and prior versions]
```

The raw identifier mapping is the row order of sorted transaction IDs, preserved in the processed node Parquet table. Edge Parquet rows refer to this mapping. Node records are available only up to the run's observation cutoff. Snapshot context is rebuilt independently from a bounded history, and the graph layers use sparse edge lists. NumPy and PyArrow implement data preparation independently of graph database infrastructure. SQLite holds local audit and replay state.

FastAPI chooses one active transaction run at startup, verifies its checkpoint and dataset hashes, and serves transaction tasks. Graph and anomaly models use the same score semantics declared in experiment metadata. The React console reads results through the backend. The local graph renderer uses Canvas edges and keyboard-focusable HTML node controls.

## Dataset-specific paths

- Elliptic uses directed transaction snapshots, fits the preprocessing on the training window, and locks new final scoring of the frozen holdout.
- IBM AML converts simulated bank-account transactions into timestamped edges. Prior-count features exclude equal timestamps, and batch jobs use numeric logistic weights. SQLite stores model versions and validated rollback evidence in the adaptation workflow.
- Elliptic++ builds wallet and transaction node types with timestamped incidence edges. The wallet console reads a local index of model predictions for held-out observations and exposes bounded observed relationship context.
- T-Finance and T-Social use memory-mapped graph views and bounded neighborhood sampling for static benchmarks.

The native console and API run on loopback. Docker runtime and security advisory validation are outstanding for the preview. [Release audit](../audits/release_readiness.md)
