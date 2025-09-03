# Copilot Instructions for sslbench

## Project Overview
- Benchmarks pretrained SSL encoders for histopathology using a compute-once, evaluate-many workflow.
- Main tasks: tile classification (TCGA-UT), ROI classification (LungHist700), and pattern ratio prediction (ANORAK).

## Architecture & Data Flow
- **Encoders (`adapters/`)**: Implement a standard interface (`preprocess`, `forward`, `emb_dim`, `metadata`).
- **Embedding (`embed/`)**: Batched inference writes HDF5 embeddings and Parquet/JSONL index.
- **Evaluation (`eval/`)**: Task-specific heads/aggregations on stored embeddings; no encoder backprop.
- **Data formats**: HDF5 for embeddings, Parquet/JSONL for tile index. Never change schema silently—add version/migration.

## Developer Workflows
- All workflows are CLI-driven via Typer; configs in `configs/`.
- Determinism is critical: always set seeds, expose `--deterministic`, log all relevant metadata.
- Use stateless commands; avoid global state.
- Example CLI:
  - `sslbench embed ...` (see below for full patterns)
  - `sslbench eval-tile ...`
  - `sslbench eval-roi ...`
  - `sslbench eval-ratios ...`

## Conventions & Patterns
- Small, composable functions (30–60 lines); IO isolated from compute.
- Full type hints, Google-style docstrings; Black + Ruff (E, F, I, B), 88 cols.
- No wildcard imports; keep acronyms consistent.
- Prefer vectorized ops and batched reads.
- All metrics, logs, and artifacts go to `runs/<timestamp_id>/`.
- Optional logging backends: W&B, MLflow (via `Logger` interface).
- Never modify embeddings in place; always write new files/groups.

## Testing & CI
- Unit tests for adapters, HDF5 IO, aggregators, metrics.
- Golden tests with synthetic cohorts.
- CI: lint + unit tests; keep runtime <2 min.

## Integration Points
- External dependencies: torch, pandas, HDF5, Typer, optional FAISS/W&B/MLflow.
- All config, paths, and metadata must be explicit—no hard-coded values.

## Example CLI Patterns
```
sslbench embed --encoder uni2 --weights /models/uni2.pt --dataset tcga-ut --tiles-root /data/TCGA-UT/tiles_20x --splits train,val,test --out /embeds/uni2_tcga_ut.h5 --index-out /embeds/uni2_tcga_ut.parquet --batch-size 256 --num-workers 8 --amp
sslbench eval-tile --embeds /embeds/uni2_tcga_ut.h5 --index /embeds/uni2_tcga_ut.parquet --config configs/eval_tile_tcga.yaml --head linear --cv 5 --calibrate
sslbench eval-roi --embeds /embeds/uni2_lunghist700.h5 --index /embeds/uni2_lunghist700.parquet --agg mean,topk:0.1,attn --head linear --cv 5
sslbench eval-ratios --embeds /embeds/uni2_anorak.h5 --index /embeds/uni2_anorak.parquet --tile-head linear --cv 5
```

## Key Files & Directories
- `adapters/`: encoder wrappers
- `embed/`: embedding logic
- `eval/`: evaluation heads/aggregators
- `configs/`: YAML configs for CLI
- `runs/`: output artifacts/logs

## AI Agent Guidance
- Always respect determinism, schema, and logging conventions.
- Flag any non-determinism, schema drift, or hidden state.
- Metrics must be computed on correct splits and aggregated properly.
- Do not introduce training loops; only evaluate frozen embeddings.
- If updating schemas/interfaces, include migration notes.

---
For unclear or missing sections, ask for feedback to iterate and improve these instructions.
