---
applyTo: '**'
---
# Project Context

This repo benchmarks **pretrained SSL encoders for histopathology** with a *compute-once, evaluate-many* workflow.

## Tasks in scope
1) **Tile classification (TCGA-UT)** — linear probe & k-NN on tile embeddings.  
2) **ROI classification (LungHist700)** — aggregate tile embeddings per ROI (mean/max/logsumexp/top-k/attention) + linear head.  
3) **Pattern ratios (ANORAK)** — predict per-ROI class proportions from tile-level soft predictions; evaluate ratio metrics.

## Core architecture
- **Encoders (adapters/)**: tiny wrappers exposing a common interface:
  - `preprocess(pil_batch) -> torch.Tensor`
  - `forward(x: Tensor[B, C, H, W]) -> Tensor[B, D]`
  - `emb_dim: int`, `metadata() -> Dict`
- **Embedding stage (embed/)**: batched inference → **HDF5** embeddings + **Parquet/JSONL** index.
- **Evaluation (eval/)**: task-specific heads/aggregations on stored embeddings (no backprop to encoder).

---

# Coding Guidelines

## General
- **Stateless CLIs, config-driven**: prefer Typer commands with explicit flags + YAML configs in `configs/`.
- **Determinism first**: set seeds; expose `--deterministic`; log CUDA/cuDNN, AMP, seeds.
- **Keep acronyms**: once an acronym is introduced, don’t re-define it repeatedly.
- **Small, composable functions**: prefer 30–60 lines; isolate IO from compute.
- **Type hints & docstrings**: full typing (mypy-friendly); Google-style docstrings.
- **Style**: Black + Ruff (E, F, I, B), 88 cols; no wildcard imports.

## Data & file formats
- **HDF5 layout**:
  - `/meta/encoder.json` (model name, weights hash, emb_dim, input_size, mpp, git commit).
  - `/embeddings/<split>/<id>` → float32 `[N_tiles, emb_dim]`, chunked, LZF.
- **Index schema (Parquet/JSONL)** — one row per tile:
  - `dataset, split, wsi_id, roi_id?, tile_idx, path?, x, y, mpp?, mag?, label?`
- **Never** silently change schema. Add a version field and migration helper if needed.

## Performance
- Use `torch.inference_mode()` + optional AMP for embedding.
- DataLoader: pinned memory, persistent workers, set `num_workers` & `prefetch_factor`.
- Prefer vectorized ops and batched reads (contiguous slices per ROI).

## Evaluation rules
- **Tile (TCGA-UT)**: Standardize embeddings → LogisticRegression (saga, L2, class_weight=“balanced”) OR LinearSVM; sweep `C`. k-NN: L2 or cosine on L2-normalized vectors; sweep `k`.
- **ROI (LungHist700)**: Aggregators = `mean|max|logsumexp|topk:p|attn`; default `mean` + `topk:0.1`. Fit linear head on aggregated features.
- **Ratios (ANORAK)**: Use *expected proportion*: mean of per-tile softmax per class; avoid argmax-counting.
- **Calibration**: temperature scaling optional; log ECE + reliability curves.
- **Metrics**:
  - Tile/ROI: accuracy, macro-F1, per-class F1, AUROC (OvR), ECE, confusion matrix.
  - Ratios: MAE, RMSE, R², Spearman ρ, JS divergence (or EMD).
- **Reporting**: always provide mean±std over seeds and a CSV/Parquet artifact per run.

## Logging
- Default logger writes JSON/CSV/Parquet to `runs/<timestamp_id>/`.
- Optional backends: W&B or MLflow via a tiny `Logger` interface:
  - `log_metrics(dict, step=None)`, `log_table(name, df)`, `log_artifact(path, name)`, `finish()`.
- Log: config, encoder metadata, dataset index hash, metrics, runtime, VRAM peak.

## Reproducibility
- Every artifact must be traceable: include `encoder.metadata()`, git commit, CLI args, env dump.
- Provide a `splits.json` / deterministic sampler; never shuffle without seed.
- Do **not** modify embeddings in place; write new files or versioned groups.

## Error handling
- Fail fast on missing columns, shape mismatches, or schema versions.
- Clear user errors (`ValueError` with actionable message). Avoid bare `except:`.

## Security & privacy
- These datasets may be clinical. **No PHI** in logs or paths.  
- Don’t upload raw data to external services by default; artifacts are opt-in.

## Testing
- Unit tests for: adapter interface, HDF5 read/write, aggregators, metrics.
- Golden tests for small synthetic cohorts (tiny HDF5 + index fixtures).
- CI: run lint + unit tests on push/PR; keep tests <2 minutes.

## PR/Review checklist (for AI & humans)
- [ ] Clear, typed APIs; docstrings updated.  
- [ ] No schema drift (or migration included).  
- [ ] Seeds + determinism respected; metrics reproducible.  
- [ ] Benchmarks write CSV/Parquet; summary includes mean±std and n seeds.  
- [ ] No hard-coded paths; all via CLI/config.  
- [ ] Logs contain metadata (encoder, commit, env).  
- [ ] Added/updated tests; coverage for new logic.  
- [ ] Performance: no obvious N^2 loops where vectorization is possible.

---

# How the AI should respond

## When generating code
- Prefer minimal dependencies; guard optional ones (e.g., FAISS, W&B).
- Provide small, focused modules; include example CLI usage in comments.
- Return `pd.DataFrame` or `dict` for metrics; write to `runs/` paths passed in args.
- Do not introduce training loops; this repo evaluates *frozen* embeddings + light heads.

## When answering questions
- Be concise and concrete; show CLI examples and file paths.
- If proposing changes to schemas or interfaces, include migration notes.

## When reviewing changes
- Flag any non-determinism, schema changes, or hidden global state.
- Check that metrics are computed on the right split and aggregated correctly.
- Verify that embeddings are not recomputed unnecessarily and that IO is batched.

---

# Ready-to-use CLI patterns

```bash
# Embed
sslbench embed --encoder uni2 --weights /models/uni2.pt \
  --dataset tcga-ut --tiles-root /data/TCGA-UT/tiles_20x \
  --splits train,val,test --out /embeds/uni2_tcga_ut.h5 \
  --index-out /embeds/uni2_tcga_ut.parquet --batch-size 256 --num-workers 8 --amp

# Tile eval (linear)
sslbench eval-tile --embeds /embeds/uni2_tcga_ut.h5 \
  --index /embeds/uni2_tcga_ut.parquet --config configs/eval_tile_tcga.yaml \
  --head linear --cv 5 --calibrate

# ROI eval
sslbench eval-roi --embeds /embeds/uni2_lunghist700.h5 \
  --index /embeds/uni2_lunghist700.parquet --agg mean,topk:0.1,attn \
  --head linear --cv 5

# Ratios eval
sslbench eval-ratios --embeds /embeds/uni2_anorak.h5 \
  --index /embeds/uni2_anorak.parquet --tile-head linear --cv 5
