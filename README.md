# sslbench

Benchmark pretrained SSL encoders for histopathology with a compute-once, evaluate-many workflow.

## Features
- Tile classification (TCGA-UT): linear probe & k-NN on tile embeddings
- ROI classification (LungHist700): aggregate tile embeddings per ROI (mean/max/logsumexp/top-k/attention) + linear head
- Pattern ratios (ANORAK): predict per-ROI class proportions from tile-level soft predictions

## Project Structure
```
sslbench/
  sslbench/
    cli.py           # Typer CLI (embed / eval / viz)
    config.py        # Pydantic settings + defaults
    adapters/        # SSL encoder wrappers
    data/            # Dataset loaders & transforms
    embed/           # Embedding logic, HDF5/Parquet IO
    eval/            # Evaluation heads, metrics, calibration
    utils/           # Seed, logging, timing, viz
  configs/           # YAML configs for CLI
  scripts/           # Example shell scripts
  runs/              # Output artifacts/logs
  pyproject.toml
  README.md
```

## Quickstart
1. Install dependencies:
   ```bash
   pip install -e .
   ```
2. Run embedding:
   ```bash
   sslbench embed --encoder uni2 --weights /models/uni2.pt --dataset tcga-ut --tiles-root /data/TCGA-UT/tiles_20x --splits train,val,test --out /embeds/uni2_tcga_ut.h5 --index-out /embeds/uni2_tcga_ut.parquet --batch-size 256 --num-workers 8 --amp
   ```
3. Run evaluation:
   ```bash
   sslbench eval-tile --embeds /embeds/uni2_tcga_ut.h5 --index /embeds/uni2_tcga_ut.parquet --config configs/eval_tile_tcga.yaml --head linear --cv 5 --calibrate
   ```

## Configuration
- All workflows are CLI-driven via Typer; configs in `configs/`
- Determinism: always set seeds, expose `--deterministic`, log all relevant metadata
- Output artifacts/logs are written to `runs/<timestamp_id>/`

## Testing & CI
- Unit tests for adapters, HDF5 IO, aggregators, metrics
- Golden tests with synthetic cohorts
- CI: lint + unit tests; runtime <2 min

## License
See LICENSE file for details.
