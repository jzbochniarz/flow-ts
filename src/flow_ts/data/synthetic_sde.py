import numpy as np


def simulate_heston(
    S0: np.ndarray,  # (C,) Initial spot prices
    v0: np.ndarray,  # (C,) Initial variances
    r: float,  # Risk-free interest rate
    kappa: np.ndarray,  # (C,) Mean-reversion speeds
    theta: np.ndarray,  # (C,) Long-term variance levels
    xi: np.ndarray,  # (C,) Vol-of-vol
    Gamma: np.ndarray,  # (2C, 2C) Correlation matrix
    T: float,  # Time horizon
    N_steps: int,  # Number of time steps
    N_paths: int,  # Number of Monte Carlo trajectories
    seed: int | None = None,
    sample_every: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    if N_steps <= 0 or N_paths <= 0:
        raise ValueError("N_steps and N_paths must be positive.")
    if sample_every <= 0 or N_steps % sample_every != 0:
        raise ValueError("sample_every must be positive and divide N_steps.")

    rng = np.random.default_rng(seed)

    C = len(S0)
    dt = T / N_steps
    sqrt_dt = np.sqrt(dt)

    L = np.linalg.cholesky(Gamma)

    output_steps = N_steps // sample_every
    S = np.empty((N_paths, output_steps + 1, C))
    v = np.empty((N_paths, output_steps + 1, C))
    S[:, 0, :] = S0
    v[:, 0, :] = v0

    x = np.repeat(np.log(S0)[np.newaxis, :], N_paths, axis=0)
    v_curr = np.repeat(v0[np.newaxis, :], N_paths, axis=0)

    output_idx = 1
    for step in range(1, N_steps + 1):
        Z = rng.standard_normal((N_paths, 2 * C))  # <-- rng, not np.random
        dW = sqrt_dt * (Z @ L.T)
        dW_S = dW[:, :C]
        dW_v = dW[:, C:]

        v_pos = np.maximum(v_curr, 0.0)
        sqrt_v_pos = np.sqrt(v_pos)

        x += (r - 0.5 * v_pos) * dt + sqrt_v_pos * dW_S
        v_curr += kappa * (theta - v_pos) * dt + xi * sqrt_v_pos * dW_v

        if step % sample_every == 0:
            S[:, output_idx, :] = np.exp(x)
            v[:, output_idx, :] = v_curr
            output_idx += 1

    return S, v


def prices_to_log_returns(prices: np.ndarray) -> np.ndarray:
    """Convert positive price paths [N, T, C] to log returns [N, T-1, C]."""
    if prices.ndim != 3 or prices.shape[1] < 2:
        raise ValueError("Prices must have shape [paths, time>=2, channels].")
    if not np.isfinite(prices).all() or np.any(prices <= 0):
        raise ValueError("Prices must be finite and positive.")
    return np.diff(np.log(prices), axis=1)
