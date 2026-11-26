# FlowTS

FlowTS is a from-scratch flow-matching model for multivariate time series. A diffusion transformer generates unconditional samples and probabilistic forecasts by inpainting observed patches. The project evaluates ETTh1 forecasts against seasonal-naive, DLinear, and Gaussian-residual DLinear baselines, and studies calibration, causal attention, and LoRA adaptation to ETTh2.

## Setup

```bash
uv sync --group dev
```

## Data

ETTh1 and ETTh2 use the standard 12/4/4-month split (8,640 / 2,880 / 2,880 rows). Validation and test files include 96 preceding context steps, and all splits use normalization statistics calculated from training data only. The CSVs are downloaded from the [ETDataset repository](https://github.com/zhouhaoyi/ETDataset/tree/main/ETT-small) and generated data is not committed.

```bash
uv run python scripts/data/prepare_ett.py --dataset all
# -> data/processed/etth1_{train,val,test}.npz and etth2_{train,val,test}.npz

```

Four-channel correlated Heston paths are the synthetic sanity and sampler-check dataset. They are simulated with four fine steps per return-frequency interval and converted to log returns using train-only normalization statistics.

```bash
uv run python scripts/data/generate_heston.py  # -> data/raw/heston_{train,val,test}.npz
uv run python scripts/data/process_heston.py   # -> data/processed/heston_{train,val,test}.npz (log-returns)
```
