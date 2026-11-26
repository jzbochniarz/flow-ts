import numpy as np

ETT_FEATURES = ("HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT")
ETT_SPLIT_LENGTHS = {"train": 8640, "val": 2880, "test": 2880}


def prepare_ett_splits(
    values: np.ndarray,
    context_len: int = 96,
) -> dict[str, dict[str, np.ndarray]]:
    """Create standard ETT splits with train-only normalization statistics.

    Validation and test arrays include the preceding context so their first
    forecast window starts exactly at the corresponding split boundary.
    """
    values = np.asarray(values)
    if values.ndim != 2 or values.shape[1] == 0:
        raise ValueError("ETT values must have shape [time, channels].")
    if not np.isfinite(values).all():
        raise ValueError("ETT values must be finite.")
    if context_len < 0 or context_len > min(ETT_SPLIT_LENGTHS["train"], ETT_SPLIT_LENGTHS["val"]):
        raise ValueError("context_len must fit within the train and validation splits.")

    train_end = ETT_SPLIT_LENGTHS["train"]
    val_end = train_end + ETT_SPLIT_LENGTHS["val"]
    test_end = val_end + ETT_SPLIT_LENGTHS["test"]
    if values.shape[0] < test_end:
        raise ValueError(f"ETT data must contain at least {test_end} rows.")

    train = values[:train_end]
    mean = train.mean(axis=0, keepdims=True, dtype=np.float64)
    std = train.std(axis=0, keepdims=True, dtype=np.float64)
    std = np.maximum(std, 1e-6)

    bounds = {
        "train": (0, train_end),
        "val": (train_end - context_len, val_end),
        "test": (val_end - context_len, test_end),
    }
    stats = {
        "mean": mean.reshape(1, 1, -1).astype(np.float32),
        "std": std.reshape(1, 1, -1).astype(np.float32),
    }
    return {
        name: {
            "paths": values[start:end].astype(np.float32),
            **stats,
        }
        for name, (start, end) in bounds.items()
    }
