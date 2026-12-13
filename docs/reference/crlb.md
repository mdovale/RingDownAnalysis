# Cramér-Rao bounds

`CRLBCalculator` evaluates the frequency and Q bounds for a decaying sinusoid in additive white Gaussian noise, with the decay time treated as known in the frequency bound. The expressions use the explicit Fisher information, summed on the sample grid.

These are bounds for that model. The plug-in numbers on a real-data analyzer result (`plugin_crlb_std_f`, `uncertainty_std_f`, `crlb_std_f`) reuse the same frequency formula with fitted amplitude, residual noise, and the cropped length. They are diagnostics. See [analyzer.md](analyzer.md).

## Goal

Compute a lower bound on the variance of a frequency estimate, and on the variance of a Q estimate, for known signal parameters.

## Scope

In: `CRLBCalculator.variance`, `standard_deviation`, `q_variance`, `q_standard_deviation`, plus the wrappers `crlb_var_f_ringdown_explicit` and `db_to_lin`.

Out: estimating those parameters from data.

## Behavior

All four calculator methods are static.

`variance(A0, sigma, fs, N, tau)` returns a lower bound on `Var(f_hat)` in hertz squared. `standard_deviation(...)` returns the square root, in hertz. `q_variance(A0, sigma, fs, N, tau, f0)` returns a lower bound on `Var(Q_hat)`. `q_standard_deviation(...)` returns the square root. `Q` itself is dimensionless, so the Q bound is dimensionless squared and the standard deviation is dimensionless.

| Argument | Meaning |
|----------|---------|
| `A0` | Initial amplitude. Must be positive. |
| `sigma` | Noise standard deviation. Must be positive. |
| `fs` | Sample rate (Hz). Must be positive. |
| `N` | Number of samples. Must be positive. |
| `tau` | Decay time (s). Must be positive. |
| `f0` | Tone frequency (Hz). Must be positive. Q methods only. |

A non-positive argument raises `ValueError`. When the weighted time sum is degenerate (below `1e-30`), the variance methods return `inf`, and the standard-deviation methods return `inf` as well.

The sums are `S0 = Σ exp(-2 t_n/τ)`, `S1 = Σ t_n exp(-2 t_n/τ)`, `S2 = Σ t_n² exp(-2 t_n/τ)`, with `t_n = n / fs` for `n = 0 … N-1`. The frequency bound is

`Var(f) ≥ 1 / ((2π)² I)`, `I = (A0² / σ²) (S2 - S1² / S0)`.

The Q bound uses `ΔS2 = S2 - S1²/S0` and `Q = π f0 τ`:

`Var(Q) ≥ (σ² τ²) / (4 A0² ΔS2) × (1 + 4 Q²)`.

`crlb_var_f_ringdown_explicit(A0, sigma, fs, N, tau)` returns `CRLBCalculator.variance(...)`.

`db_to_lin(x_db)` returns `10^(x_db/10)`, the power ratio used to turn `snr_db` into `A0² / (2 σ²)`. It does not check the sign of `x_db`.

```python
import numpy as np
from ringdownanalysis import CRLBCalculator, db_to_lin

A0 = 1.0
sigma = np.sqrt((A0**2 / 2.0) / db_to_lin(60.0))
std_f = CRLBCalculator.standard_deviation(A0=A0, sigma=sigma, fs=500.0, N=2000, tau=1.0)
std_q = CRLBCalculator.q_standard_deviation(
    A0=A0, sigma=sigma, fs=500.0, N=2000, tau=1.0, f0=50.0
)
print(std_f, std_q)
```

`sigma` here is the same noise level `RingDownSignal` stores for `A0=1` and `snr_db=60`.

## Key files

`ringdownanalysis/crlb.py`. Wrappers are in `ringdownanalysis/compat.py`.
