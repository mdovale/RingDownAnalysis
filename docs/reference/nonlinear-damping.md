# Nonlinear damping

`fit_nonlinear_damping` fits an amplitude-dependent decay and a frequency pull to the segments from `SegmentedDemodEstimator`. A single Q is then an average over the window. The fit reports the zero-amplitude decay instead.

The local decay rate is

`1/τ(A) = 1/τ0 + β A`

and the local frequency is

`f(A) = f_zero + f_pull A`

with `A` in the same signal units as the segment amplitudes. `Q0 = π f_zero τ0`.

## Goal

Estimate `τ0`, `β`, `f_zero`, and `f_pull` from one demodulated decay.

## Scope

In: `fit_nonlinear_damping`, `NonlinearDampingResult`, and the methods `tau_at` and `q_at`.

Out: producing the segments. Run [segmented demodulation](segmented-demodulation.md) first.

## Behavior

`fit_nonlinear_damping(demod_result, *, min_segments=12, min_amplitude_efolds=1.0)` returns a `NonlinearDampingResult`.

`demod_result` is a `SegmentedDemodResult`. The fit uses rows where `decay_mask` is true, the floor-corrected amplitudes `amplitude_corrected`, and the segment frequencies `f_seg`.

Fewer than `min_segments` decay rows returns `status="invalid"` and reason `nonlinear_insufficient_decay_segments`. The log-amplitude span (maximum minus minimum of `log A`) must be at least `min_amplitude_efolds`, or the status is `"invalid"` with reason `nonlinear_amplitude_span_too_small`. A non-negative single-exponential slope returns `nonlinear_nondecaying_amplitude`. A failed `least_squares` returns `nonlinear_fit_failed`. In every invalid case the numeric fields are `None` and `valid` is `False`.

On a completed fit the amplitude model is the closed form of `dA/dt = -A (1/τ0 + β A)`, fit in log amplitude. `|β|` is bounded so that, at the largest fitted amplitude, the amplitude-dependent rate stays within about 100 times the single-exponential rate. Frequency is a separate straight line of `f_seg` versus amplitude.

| Field | Unit |
|-------|------|
| `tau0` | seconds |
| `beta` | 1 / (seconds × amplitude) |
| `a0` | signal amplitude |
| `Q0` | dimensionless, `π f_zero τ0` |
| `f_zero` | hertz |
| `f_pull` | hertz per amplitude unit |
| `tau0_stderr`, `beta_stderr`, `f_zero_stderr`, `f_pull_stderr` | same units as the matching parameter |
| `log_residual_rms` | RMS of the log-amplitude residual |
| `n_segments` | decay segments used |
| `t_fit`, `amplitude_fit`, `model_amplitude` | samples the curve was fit to, and the model at those times |

The standard errors come from the fit Jacobian (amplitude parameters) and from the linear frequency regression. They assume uncorrelated segment residuals.

`valid` is `True` only when `status` is `"valid"`. Two warnings still return the numbers, with `valid=False`:

- `nonlinear_beta_at_bound` when `|β|` sits on the cap
- `nonlinear_amplitude_span_below_two_efolds` when the log-amplitude span is below 2

`tau_at(amplitude)` returns `1 / (1/τ0 + β A)`. It raises `ValueError` when `tau0` or `beta` is `None`. `q_at(amplitude)` returns `π f(A) τ(A)`. It raises `ValueError` when the frequency line is missing, and it calls `tau_at`. Both accept a float or an array. A warning result still has the coefficients, so both methods run; an invalid result raises.

```python
import numpy as np
from ringdownanalysis import SegmentedDemodEstimator, fit_nonlinear_damping

fs = 500.0
t = np.arange(int(8.0 * fs)) / fs
x = np.exp(-t / 1.5) * np.cos(2.0 * np.pi * 50.0 * t)
demod = SegmentedDemodEstimator().estimate(t, x, fs, f_init=50.0)
nl = fit_nonlinear_damping(demod)
print(nl.status, nl.tau0, nl.beta, nl.Q0, nl.f_zero, nl.f_pull)
print(float(nl.q_at(0.5)))
```

This carrier is a single exponential (`β = 0` in the truth). An 8-second record at 50 Hz and `τ = 1.5 s` gives the fit more than twelve decay segments and more than one e-fold of amplitude.

## Key files

`ringdownanalysis/nonlinear.py`.
