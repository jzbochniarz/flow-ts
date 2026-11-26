import numpy as np

from flow_ts.data.dataset import TimeSeriesDataset
from flow_ts.data.ett import prepare_ett_splits


def test_dataset_indexing(tmp_path):
    # Setup dummy .npz
    dummy_data = np.random.randn(2, 50, 4).astype(np.float32)
    mean = np.mean(dummy_data, axis=(0, 1), keepdims=True)
    std = np.std(dummy_data, axis=(0, 1), keepdims=True)

    path = tmp_path / "dummy.npz"
    np.savez(tmp_path / "dummy.npz", paths=dummy_data, mean=mean, std=std)

    ds = TimeSeriesDataset(str(path), window_len=10, stride=5)

    assert len(ds) == 2 * ((50 - 10) // 5 + 1)
    sample = ds[0]
    assert sample.shape == (10, 4)


def test_ett_splits_use_train_statistics_and_keep_context():
    values = np.arange(14400 * 2, dtype=np.float64).reshape(14400, 2)

    splits = prepare_ett_splits(values)

    assert splits["train"]["paths"].shape == (8640, 2)
    assert splits["val"]["paths"].shape == (2880 + 96, 2)
    assert splits["test"]["paths"].shape == (2880 + 96, 2)
    np.testing.assert_array_equal(splits["val"]["paths"][:96], values[8544:8640])
    np.testing.assert_array_equal(splits["test"]["paths"][:96], values[11424:11520])

    expected_mean = values[:8640].mean(axis=0)
    expected_std = values[:8640].std(axis=0)
    np.testing.assert_allclose(splits["test"]["mean"].reshape(-1), expected_mean)
    np.testing.assert_allclose(splits["test"]["std"].reshape(-1), expected_std)
    np.testing.assert_array_equal(splits["train"]["mean"], splits["val"]["mean"])


def test_prepared_ett_validation_data_loads_as_forecast_windows(tmp_path):
    values = np.tile(np.arange(14400, dtype=np.float32)[:, None], (1, 2))
    val = prepare_ett_splits(values)["val"]
    path = tmp_path / "etth1_val.npz"
    np.savez(path, **val)

    ds = TimeSeriesDataset(path, window_len=192, stride=24)

    assert len(ds) == 117
    expected = (values[8544:8736] - val["mean"].reshape(1, -1)) / val["std"].reshape(1, -1)
    np.testing.assert_allclose(ds[0].numpy(), expected)


def test_ett_splits_reject_short_or_nonfinite_data():
    with np.testing.assert_raises(ValueError):
        prepare_ett_splits(np.zeros((100, 2)))

    values = np.zeros((14400, 2))
    values[0, 0] = np.nan
    with np.testing.assert_raises(ValueError):
        prepare_ett_splits(values)
