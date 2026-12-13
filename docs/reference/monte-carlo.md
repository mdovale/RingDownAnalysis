# Monte Carlo

`MonteCarloAnalyzer` draws many noisy ring-downs from `RingDownSignal` and records how far the NLS and DFT fits land from the true frequency and the true Q. It also evaluates `CRLBCalculator` at the true parameters.

## Goal

Compare estimator scatter with the Cramér-Rao bound on a known decaying sinusoid.

## Scope

In: `MonteCarloAnalyzer.run` and the wrapper `monte_carlo_analysis`.

Out: `Q_selected` and segmented demodulation. Each trial calls `estimate_full` on the NLS and DFT estimators only.

## Behavior

`MonteCarloAnalyzer(nls_estimator=None, dft_estimator=None)`. The default DFT estimator is `DFTFrequencyEstimator(window="rect", use_zeropad=False)`. That is a different zero-padding choice from `RingDownAnalyzer`, which leaves zero-padding on.

`run(f0=5.0, fs=100.0, N=1_000_000, A0=1.0, snr_db=60.0, Q=10000.0, n_mc=100, seed=42, n_workers=None, timeout_per_trial=30.0)` returns a dictionary. Parameters mean the same thing as on `RingDownSignal`: frequency and sample rate in hertz, `N` samples, amplitude, initial SNR in decibels, and quality factor. `tau` on the result is `Q / (π f0)` seconds. `seed` seeds each trial as `seed + trial_index`.

`n_mc > 10` uses a process pool. `n_workers=None` then means `cpu_count()`. `timeout_per_trial` is the per-trial timeout in seconds on that pool only. A sequential run (`n_mc <= 10`, or no multiprocessing) does not apply the timeout. The method prints a short progress log.

Frequency errors are `f_hat - f0` in hertz. Q errors are `Q_hat - Q` when `estimate_full` returned a Q, and are omitted when `Q` is `None`. A trial that raises, or that times out in the pool, stores `None` and is left out of the arrays. The arrays can therefore be shorter than `n_mc`.

`stats["nls"]`, `stats["dft"]`, `stats["q_nls"]`, and `stats["q_dft"]` each hold `mean`, `std`, and `rmse` of the errors that were kept. `std` uses a sample divisor (`ddof=1`). An empty error list yields NaN.

`crlb_std` and `crlb_std_q` are `CRLBCalculator` standard deviations at the true `A0`, `sigma`, `fs`, `N`, `tau`, and `f0`. They are in hertz and in dimensionless Q units.

The dictionary also echoes `f0`, `Q`, `tau`, `fs`, `N`, and `snr_db`, and includes the error arrays `errors_nls`, `errors_dft`, `errors_q_nls`, and `errors_q_dft`.

`monte_carlo_analysis(...)` constructs a default `MonteCarloAnalyzer` and returns `run(...)`. The defaults match `run`, including `N=1_000_000`. Pass a smaller `N` when you want a quick check.

```python
import numpy as np
from ringdownanalysis import MonteCarloAnalyzer

mc = MonteCarloAnalyzer().run(
    f0=50.0,
    fs=500.0,
    N=2000,
    A0=1.0,
    snr_db=60.0,
    Q=np.pi * 50.0,
    n_mc=4,
    seed=7,
)
print(mc["stats"]["nls"]["std"], mc["crlb_std"])
```

Four trials stay in-process. `stats["nls"]["std"]` is the sample standard deviation of `f_nls - 50` in hertz. `crlb_std` is the frequency bound at these parameters.

## Key files

`ringdownanalysis/monte_carlo.py`. The wrapper is `monte_carlo_analysis` in `ringdownanalysis/compat.py`.
