# Signals

`RingDownSignal` builds one noisy decaying sinusoid. `generate_pathological_ringdown` adds drift, a driven plateau, amplitude-dependent damping, or a wandering baseline. `generate_driven_plateau` is the plateau piece by itself.

## Goal

Make a synthetic record whose frequency, decay time, and noise level are known.

## Scope

In: `RingDownSignal`, `generate_ringdown`, `generate_driven_plateau`, and `generate_pathological_ringdown`.

Out: estimators and the analyzer. Those consume the arrays these functions return.

## Behavior

`RingDownSignal(f0, fs, N, A0=1.0, snr_db=60.0, Q=10000.0)` stores the parameters and two derived ones.

`tau` is `Q / (π f0)` seconds. `sigma` follows from the initial signal-to-noise ratio in decibels:

`10^(snr_db/10) = A0² / (2 σ²)`

so `σ = A0 / sqrt(2 × 10^(snr_db/10))`. `snr_db` may be negative. `f0`, `fs`, `N`, `A0`, and `Q` must be positive. A non-positive value raises `ValueError`. `N` is stored as an `int`.

`t` is `arange(N) / fs` seconds, starting at 0. The property `T` is `N / fs` seconds, one sample past the last timestamp `t[-1] = (N - 1) / fs`.

`generate(phi0=None, rng=None)` returns `(t, x, phi0)`. The clean signal is `A0 exp(-t/tau) cos(2π f0 t + phi0)`. White Gaussian noise of standard deviation `sigma` is added. When `phi0` is omitted it is drawn uniformly from `[-π, π)`. When `rng` is omitted, `numpy.random.default_rng()` is used. `get_signal()` and `get_phase()` return the arrays from the last `generate` call, or `None` before that call.

`generate_ringdown(f0, fs, N, A0=1.0, snr_db=60.0, Q=10000.0, rng=None)` is the same generator. It returns `(t, x, sigma, phi0, tau)`.

```python
import numpy as np
from ringdownanalysis import RingDownSignal, generate_ringdown

signal = RingDownSignal(f0=50.0, fs=500.0, N=2000, Q=np.pi * 50.0)
t, x, phi0 = signal.generate(rng=np.random.default_rng(7))

t2, x2, sigma, phi0_2, tau = generate_ringdown(
    f0=50.0,
    fs=500.0,
    N=2000,
    Q=np.pi * 50.0,
    rng=np.random.default_rng(7),
)
```

With `Q = π f0`, `signal.tau` is 1 second.

## Driven plateau

`generate_driven_plateau(n, fs, f0, tau, rms_target, rng)` returns a length-`n` array. It is an AR(2) resonator at frequency `f0` and decay time `tau`, driven by white noise. The pole radius is `r = 1 - dt/tau` with `dt = 1/fs`. The series is scaled so the standard deviation of the second half equals `rms_target`.

`n` must be at least 3. `f0` must sit below the Nyquist frequency (`2π f0 / fs < π`). A failed scale raises `ValueError`. `rng` is required.

```python
import numpy as np
from ringdownanalysis import generate_driven_plateau

plateau = generate_driven_plateau(
    n=2000,
    fs=500.0,
    f0=50.0,
    tau=1.0,
    rms_target=0.02,
    rng=np.random.default_rng(1),
)
```

## Pathological ring-down

`generate_pathological_ringdown` starts from a decaying carrier and adds the ingredients you turn on.

| Argument | Meaning |
|----------|---------|
| `f0`, `fs`, `duration` | Carrier frequency (Hz), sample rate (Hz), length (s). Required. |
| `a0=1.0` | Initial amplitude. |
| `tau=1.0` | Decay time (s). With `damping_beta` set, this is the zero-amplitude decay time. |
| `sigma_white=0.0` | Added white-noise standard deviation. |
| `freq_pull=0.0` | Frequency shift in Hz per amplitude unit: `f(t) = f0 + freq_pull A(t)`. |
| `linear_drift=0.0` | Frequency ramp in Hz/s. |
| `f_trajectory=None` | `(t_points, f_points)` interpolated onto the samples. Replaces `freq_pull` and `linear_drift`. |
| `plateau_rms=0.0` | RMS of an added `generate_driven_plateau` series. |
| `baseline_wander_rms=0.0` | RMS of a random walk smoothed by a one-minute moving average. |
| `damping_beta=None` | Amplitude-dependent damping, `1/τ(A) = 1/τ + beta A`. `None` keeps a single exponential. |
| `rng=None` | Generator. Pass a seeded generator when any random ingredient is on. |

The sample count is `round(duration * fs)` and must be at least 3, or the function raises `ValueError`. Time starts at 0. The carrier phase is `2π` times the cumulative sum of the instantaneous frequency divided by `fs`.

```python
import numpy as np
from ringdownanalysis import generate_pathological_ringdown

t, x = generate_pathological_ringdown(
    f0=50.0,
    fs=500.0,
    duration=4.0,
    a0=1.0,
    tau=1.0,
    sigma_white=0.01,
    linear_drift=1e-3,
    rng=np.random.default_rng(1),
)
```

## Key files

`ringdownanalysis/signal.py`. The compatibility wrapper `generate_ringdown` lives in `ringdownanalysis/compat.py`.
