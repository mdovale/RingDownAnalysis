# Envelope diagnostic

`q_envelope_diagnostic` measures a robust peak-to-peak amplitude in sliding windows and fits a straight line to log amplitude versus time. The slope is an incoherent decay time. Pass a candidate Q and the same call says whether that candidate matches the measured slope.

## Goal

Provide a decay estimate that does not assume one global phase, and a check against some other Q.

## Scope

In: `q_envelope_diagnostic` and `QEnvelopeDiagnostic`.

Out: segmented demodulation, which models a driven floor. This diagnostic does not. A window that runs deep into a plateau biases the slope high.

## Behavior

`q_envelope_diagnostic(t, data, f_hz, q=None, *, cycles_per_window=3.0, step_cycles=1.0, max_windows=500, min_windows=5, min_amplitude_fraction=0.05, candidate_log_rmse_warning=0.5, candidate_slope_mismatch_warning=0.75)` returns a `QEnvelopeDiagnostic`.

`t` and `data` are one-dimensional, equal length, and finite. `t` must be strictly increasing. Those failures raise `ValueError`. Fewer than three samples returns `status="invalid"` and reason `envelope_insufficient_samples`. A non-positive `f_hz` returns `status="invalid"` and reason `envelope_frequency_missing_or_nonpositive`. `cycles_per_window` and `step_cycles` must be positive. `max_windows` must be at least 1. `min_windows` must be at least 2. Bad values raise `ValueError`.

`f_hz` is the tone frequency in hertz. It sets the window length (`cycles_per_window` periods, and at least five sample intervals) and the step (`step_cycles` periods). Windows are spread across the record, at most `max_windows` of them.

In a window of at least five samples the amplitude is half the difference between the 95th and 5th percentiles. Shorter windows use half the peak-to-peak range. The fit keeps windows at or above `min_amplitude_fraction` times the largest positive amplitude, and relaxes that floor to 1 percent when too few windows remain. A robust second pass drops large log-amplitude residuals.

The slope of `log(amplitude)` versus time has units of 1/seconds. A negative finite slope gives

`τ = -1 / slope` seconds, and `Q = π f_hz τ`.

A non-negative slope returns `status="invalid"` and reason `envelope_nondecaying_log_slope`, with `tau` and `Q` left as `None`. Too few windows returns `envelope_insufficient_windows`, `envelope_insufficient_positive_windows`, or `envelope_insufficient_high_snr_windows`.

`t_mid`, `amplitude`, `used`, and `fitted_amplitude` are the window centers (seconds from the first sample), the measured amplitudes, the mask of windows in the fit, and the exponential of the fitted line. `log_amplitude_slope`, `log_amplitude_intercept`, `log_amplitude_rmse`, and `slope_stderr` describe that line. `n_windows` and `n_windows_used` are the counts. `method` is `"sliding_peak_to_peak_log_envelope"`.

When `q` is finite and positive, the diagnostic rebuilds an exponential with decay time `q / (π f_hz)`, anchored to the first fitted window. `candidate_agrees` is `True` when the candidate's log residual RMS is at most `candidate_log_rmse_warning` and the relative slope mismatch is at most `candidate_slope_mismatch_warning`. A mismatch sets `status="warning"`, appends `candidate_q_envelope_mismatch`, and leaves `valid=True`: the envelope's own `Q` is still the slope estimate. `candidate_q`, `candidate_tau`, `candidate_amplitude`, `candidate_log_rmse`, and `candidate_slope_mismatch` hold the comparison. They stay `None` when `q` is omitted.

```python
import numpy as np
from ringdownanalysis import q_envelope_diagnostic

fs = 500.0
t = np.arange(2000) / fs
x = np.exp(-t / 1.0) * np.cos(2.0 * np.pi * 50.0 * t)
env = q_envelope_diagnostic(t, x, f_hz=50.0, q=np.pi * 50.0)
print(env.Q, env.tau, env.valid, env.candidate_agrees)
```

The candidate here is the true `Q = π × 50` of a one-second decay, so `candidate_agrees` compares that value with the measured slope.

## Key files

`ringdownanalysis/q_envelope.py`.
