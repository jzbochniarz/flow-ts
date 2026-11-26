import runpy
from pathlib import Path

import numpy as np
import pytest
from omegaconf import OmegaConf

from flow_ts.data.synthetic_sde import prices_to_log_returns, simulate_heston

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts" / "data"
generate_heston = runpy.run_path(str(SCRIPTS_DIR / "generate_heston.py"))["main"]
process_heston = runpy.run_path(str(SCRIPTS_DIR / "process_heston.py"))["main"]


def _simulate(sample_every: int) -> tuple[np.ndarray, np.ndarray]:
    return simulate_heston(
        S0=np.array([100.0, 80.0]),
        v0=np.array([0.04, 0.05]),
        r=0.02,
        kappa=np.array([2.0, 1.5]),
        theta=np.array([0.04, 0.05]),
        xi=np.array([0.3, 0.25]),
        Gamma=np.eye(4),
        T=1.0,
        N_steps=8,
        N_paths=3,
        seed=42,
        sample_every=sample_every,
    )


def test_heston_subsampling_matches_fine_simulation():
    fine_prices, fine_variance = _simulate(sample_every=1)
    sampled_prices, sampled_variance = _simulate(sample_every=2)

    assert sampled_prices.shape == (3, 5, 2)
    assert sampled_variance.shape == (3, 5, 2)
    np.testing.assert_array_equal(sampled_prices, fine_prices[:, ::2])
    np.testing.assert_array_equal(sampled_variance, fine_variance[:, ::2])


def test_heston_subsampling_requires_divisible_step_count():
    with pytest.raises(ValueError, match="divide N_steps"):
        simulate_heston(
            S0=np.array([100.0]),
            v0=np.array([0.04]),
            r=0.02,
            kappa=np.array([2.0]),
            theta=np.array([0.04]),
            xi=np.array([0.3]),
            Gamma=np.eye(2),
            T=1.0,
            N_steps=5,
            N_paths=1,
            sample_every=2,
        )


def test_prices_to_log_returns():
    prices = np.array([[[100.0], [110.0], [99.0]]])

    returns = prices_to_log_returns(prices)

    np.testing.assert_allclose(returns[0, :, 0], [np.log(1.1), np.log(0.9)])


def test_prices_to_log_returns_rejects_nonpositive_prices():
    with pytest.raises(ValueError, match="finite and positive"):
        prices_to_log_returns(np.array([[[100.0], [0.0]]]))


def test_heston_generation_and_processing_pipeline(tmp_path):
    config = OmegaConf.create(
        {
            "n_assets": 4,
            "asset_param_ranges": {
                "S0": [50.0, 150.0],
                "v0": [0.02, 0.06],
                "kappa": [1.0, 3.0],
                "theta": [0.02, 0.06],
                "xi": [0.2, 0.4],
            },
            "asset_sampling_seed": 7,
            "market": {"r": 0.02},
            "correlation": {
                "rho_price_price": 0.3,
                "rho_vol_vol": 0.2,
                "rho_leverage": -0.7,
                "rho_cross_price_vol": 0.0,
            },
            "simulation": {"T": 1.0, "N_steps": 8, "substeps_per_return": 2},
            "splits": {
                "train": {"N_paths": 3, "seed": 42},
                "val": {"N_paths": 2, "seed": 43},
                "test": {"N_paths": 2, "seed": 44},
            },
        }
    )
    config_path = tmp_path / "heston.yaml"
    OmegaConf.save(config, config_path)
    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"

    generate_heston(config_path, raw_dir)
    process_heston(raw_dir, processed_dir)

    with np.load(raw_dir / "heston_train.npz") as raw:
        assert raw["paths"].shape == (3, 9, 4)
        assert raw["v"].shape == (3, 9, 4)
        assert "mean" not in raw

    with np.load(processed_dir / "heston_train.npz") as train:
        assert train["paths"].shape == (3, 8, 4)
        train_mean = train["mean"]
        train_std = train["std"]
        np.testing.assert_allclose(train_mean, train["paths"].mean(axis=(0, 1), keepdims=True))

    for split in ("val", "test"):
        with np.load(processed_dir / f"heston_{split}.npz") as data:
            np.testing.assert_array_equal(data["mean"], train_mean)
            np.testing.assert_array_equal(data["std"], train_std)
