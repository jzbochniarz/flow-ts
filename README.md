# FlowTS

Domain-agnostic flow matching engine for multivariate time series generation, forecasting, and imputation. Deterministic patchifier/tokenizer + OT-conditional flow matching, with pluggable denoising backbones (DiT, TSMixer).

## Setup

```bash
uv sync --group dev
```

## Data

Synthetic multivariate Heston paths (SDE-simulated, ground-truth-controlled). A real-world benchmark (ETT/Electricity/Traffic/OHLCV) will be added as the primary real-data evaluation.

```bash
uv run python scripts/data/generate_heston.py  # -> data/raw/heston_{train,val,test}.npz
uv run python scripts/data/process_heston.py   # -> data/processed/heston_{train,val,test}.npz (log-returns)
```
