# Frequency estimators

`NLSFrequencyEstimator` fits the decaying sinusoid in the time domain. `DFTFrequencyEstimator` finds the peak of a windowed spectrum and, in `estimate_full`, then fits the decay with that frequency held fixed. Both return frequency in hertz. When a decay time is available, `Q = π f τ`.

## Goal

Estimate the tone frequency of one uniformly sampled record, and optionally its decay time and quality factor.

## Scope

In: `FrequencyEstimator`, `NLSFrequencyEstimator`, `DFTFrequencyEstimator`, `EstimationResult`, and the wrappers `estimate_freq_nls_ringdown`, `estimate_freq_dft`, and `estimate_freq_dft_optimized`.

Out: profile-likelihood Q, segmented demodulation, and the analyzer crop. Those have their own notes.

## Behavior

`FrequencyEstimator` is abstract. Construct `NLSFrequencyEstimator` or `DFTFrequencyEstimator`.

`x` must be a one-dimensional NumPy array of at least two finite numeric samples. Anything else raises `TypeError` (not an ndarray) or `ValueError` (shape, length, dtype, NaN, or Inf). `fs` must be a positive finite float, in hertz, or `estimate` raises `ValueError`.

A failed optimizer does not raise. The result falls back to the initializer and sets `success=False` and `used_fallback=True`. `estimate` still returns a float: the frequency field of that result. Read `estimate_full` when you need to know whether the fit converged.

`EstimationResult` is a named tuple:

| Field | Meaning |
|-------|---------|
| `f` | Frequency (Hz). |
| `tau` | Decay time (s), or `None`. |
| `Q` | `π f τ`, or `None` when `tau` is missing. |
| `success` | `True` when the fit was kept. |
| `used_fallback` | `True` when the returned frequency is the initializer. |
| `message` | Solver message, or a short reason for the fallback. |
| `nfev` | Function evaluations, or `None` / `0` when no solve ran. |

The initializer frequency comes from a Hann-windowed real FFT of the demeaned record, refined by a Lorentzian fit about the peak. The initializer amplitude is checked against the sample standard deviation and replaced when it is far from that scale.

## Nonlinear least squares

`NLSFrequencyEstimator(tau_known=None)`. Leave `tau_known` unset to estimate frequency and decay together. Pass a positive decay time in seconds to hold `τ` fixed; `Q` then uses that value.

`estimate(x, fs, **kwargs)` returns the frequency in hertz. `estimate_full(x, fs, **kwargs)` returns an `EstimationResult`.

Optional keyword arguments:

| Argument | Meaning |
|----------|---------|
| `initial_params` | `(f0_init, phi0_init, A0_init, c0)`. Skips the FFT initializer. |
| `tau_init` | Decay-time seed in seconds, used only when `tau_known` is `None`. |
| `max_nfev` | Default `500`. |
| `ftol`, `xtol`, `gtol` | Default `1e-8`. Passed to `scipy.optimize.least_squares` (`method="trf"`). |

The frequency search is centered on the initializer and spans `max(0.2 f0_init, 2 fs/N)` on each side, clipped to `[0, fs/2]`. A kept frequency must lie in `[0, fs/2]`. When the initializer is positive, it must also lie within half of that initializer. A decay time must fall inside the solver bounds, which sit between one sample and at least ten record lengths.

A record with no AC content after the mean is removed returns the initializer, `success=False`, and the message `"Signal has no resolved AC content after demeaning"`. With `tau_known` set, `tau` and `Q` are still filled from that known decay. With `tau_known` left unset, `tau` and `Q` are `None`.

```python
import numpy as np
from ringdownanalysis import DFTFrequencyEstimator, NLSFrequencyEstimator, RingDownSignal

signal = RingDownSignal(f0=50.0, fs=500.0, N=2000, A0=1.0, snr_db=60.0, Q=np.pi * 50.0)
_t, x, _phi0 = signal.generate(rng=np.random.default_rng(7))

nls = NLSFrequencyEstimator().estimate_full(x, signal.fs)
dft = DFTFrequencyEstimator(window="hann", f_min=10.0).estimate_full(x, signal.fs)
print(nls.f, nls.tau, nls.Q, nls.success)
print(dft.f, dft.tau, dft.Q, dft.success)
```

`estimate_freq_nls_ringdown(x, fs, tau_known=None)` constructs an `NLSFrequencyEstimator` and returns `estimate(x, fs)`.

## DFT peak

`DFTFrequencyEstimator(window="rect", use_zeropad=True, pad_factor=4, lorentzian_points=7, kaiser_beta=9.0, f_min=0.0)`.

`window` is `"rect"`, `"hann"`, `"kaiser"`, or `"blackman"`. Any other string raises `ValueError` with the message `Unknown window: ...`. `kaiser_beta` is the Kaiser β. `use_zeropad=True` FFTs a buffer of length `pad_factor * N`. `f_min` drops spectral bins below that frequency in hertz before the peak search. Use it when a ramp dominates the low-frequency bins.

`estimate` returns the Lorentzian-interpolated peak frequency in hertz. The fit uses an odd number of bins covering about 1.2 mHz, and at least `lorentzian_points` bins. A peak on the first or last bin skips the interpolation (`success=False` on `estimate_full`). A record with no resolved AC content returns `fs / N` with `success=False`.

`estimate_full` then fits `A0`, phase, `τ`, and a constant with the DFT frequency held fixed. The decay seed is `tau_init` or an RMS-envelope guess. Solver defaults match the NLS fit (`max_nfev=500`, tolerances `1e-8`). If that second fit fails, `f` is still the DFT frequency and `tau` and `Q` are `None`.

`estimate(..., **kwargs)` ignores extra keywords. `estimate_full` accepts `initial_params`, `tau_init`, `max_nfev`, `ftol`, `xtol`, and `gtol` for the decay step.

Two wrappers fix the zero-padding:

- `estimate_freq_dft(x, fs, window="rect", kaiser_beta=9.0)` uses `use_zeropad=False` and `pad_factor=1`.
- `estimate_freq_dft_optimized(x, fs, window="rect", use_zeropad=True, pad_factor=4, lorentzian_points=7, kaiser_beta=9.0)` is the zero-padded path. Neither wrapper accepts `f_min`; both return a float from `estimate`.

`RingDownAnalyzer` builds `DFTFrequencyEstimator(window="rect")`, so its DFT step zero-pads by 4. `MonteCarloAnalyzer` builds the DFT estimator with `use_zeropad=False`.

## Key files

`ringdownanalysis/estimators.py`. Wrappers are in `ringdownanalysis/compat.py`.
