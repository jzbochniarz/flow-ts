"""Transform raw Heston price paths into log-returns, with train-derived norm stats baked in."""

from pathlib import Path

import numpy as np

from flow_ts.data.synthetic_sde import prices_to_log_returns

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")
SPLITS = ["train", "val", "test"]  # order matters — train first, stats derived from it


def main(raw_dir: Path = RAW_DIR, processed_dir: Path = PROCESSED_DIR) -> None:
    processed_dir.mkdir(parents=True, exist_ok=True)

    mean, std = None, None
    for split in SPLITS:
        with np.load(raw_dir / f"heston_{split}.npz") as raw:
            returns = prices_to_log_returns(raw["paths"])

        if split == "train":
            mean = returns.mean(axis=(0, 1), keepdims=True)
            std = returns.std(axis=(0, 1), keepdims=True) + 1e-6
        elif mean is None or std is None:
            raise RuntimeError("Train split must be processed before validation and test.")

        np.savez(
            processed_dir / f"heston_{split}.npz",
            paths=returns,  # log-returns, NOT normalized
            mean=mean,
            std=std,
        )
        print(f"Processed {split}: {returns.shape} log-returns")


if __name__ == "__main__":
    main()
