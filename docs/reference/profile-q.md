# Profile Q

`ProfileQEstimator` holds the frequency fixed and scans the decay time. At each trial `τ` the amplitude, phase, and constant offset are linear least squares. The scan of residual sum of squares is the profile. A finite Q is reported only when that profile closes on both sides of the minimum.

## Goal

Report a coherent Q, a 95% interval, or a one-sided limit, for one record.

## Scope

In: `ProfileQEstimator` and `QProfileResult`.

Out: the envelope and drift gates the analyzer applies after this estimate. Those can clear `Q` and set status `"warning"` even when this function returned `valid=True`. See [analyzer.md](analyzer.md).

## Behavior

`ProfileQEstimator(*, n_grid=161, chi2_threshold=3.841458820694124, tau_max_record_multiplier=100.0, tau_init_span=20.0)`.

`n_grid` must be at least 25. `chi2_threshold` must be positive and finite. `tau_max_record_multiplier` and `tau_init_span` must be finite and greater than 1. A bad value raises `ValueError`. The default threshold is the 95% critical value of a chi-square law with one degree of freedom.

`estimate(t, data, fs, *, f_init=None, tau_init=None, tau_bounds=None, n_grid=None)` returns a `QProfileResult`.

`t` and `data` are one-dimensional, equal length, and finite. `t` must be strictly increasing. `fs` must be a positive finite float. Those checks raise `ValueError`. A record shorter than five samples returns `status="invalid"` and reason `profile_insufficient_samples` and does not raise. A call-level `n_grid` below 25 raises `ValueError`.

Frequency is `f_init` when that value is finite and positive. Otherwise it is the DFT initializer. A frequency outside `(0, fs/2)` returns `status="failed"` and reason `profile_frequency_missing_or_out_of_range`. No resolved AC content returns `status="invalid"` and reason `profile_no_resolved_ac_content`.

`tau_bounds`, when set, is `(tau_min, tau_max)` in seconds. Otherwise the scan runs from `tau_init / tau_init_span` up to the larger of `tau_init * tau_init_span` and `duration * tau_max_record_multiplier`. A missing `tau_init` is replaced by the RMS-envelope seed. Invalid bounds raise `ValueError`.

The profile statistic at each grid `τ` is

`Δ = dof × log(RSS / RSS_min)`

with `dof = N - 3`. A grid point is inside the interval when `Δ` is at most `chi2_threshold`. The reported interval endpoints are interpolated in `log(τ)`.

`Q = π f_hat τ_hat` when the interval has both ends and the minimum is interior. Otherwise `Q` is `None`.

| `status` | What you can quote |
|----------|--------------------|
| `valid` | `Q` and `ci95`, a `(low, high)` pair in the same dimensionless units. |
| `lower_limit` | `lower_limit_95` only. Reason includes `profile_open_high`. |
| `upper_limit` | `upper_limit_95` only. Reason includes `profile_open_low`. |
| `unbounded` | No finite endpoint. Reason includes `profile_does_not_cross_threshold`. |
| `invalid` | The record cannot support the fit (`profile_insufficient_samples`, `profile_no_resolved_ac_content`, `profile_amplitude_unresolved`). |
| `failed` | The frequency was unusable, the least squares failed, or the minimum sat outside the threshold region. |

A minimum on the first or last grid point adds `profile_min_at_lower_tau_bound` or `profile_min_at_upper_tau_bound` and is not `valid`.

`profile_tau`, `profile_q`, and `profile_delta` are the scanned arrays, including the refined minimum. `profile_q` is `π f_hat` times `profile_tau` at every grid point, including points that are not a reported Q. `rss_min`, `sigma` (`sqrt(RSS_min / dof)`), `dof`, and `n_grid` describe that scan. `method` is `"fixed_frequency_log_tau_variable_projection"`.

```python
import numpy as np
from ringdownanalysis import ProfileQEstimator

fs = 500.0
t = np.arange(2000) / fs
x = np.exp(-t / 1.0) * np.cos(2.0 * np.pi * 50.0 * t)
profile = ProfileQEstimator().estimate(t, x, fs, f_init=50.0, tau_init=1.0)
print(profile.Q, profile.status, profile.ci95, profile.f_hat, profile.tau_hat)
```

## Algorithm

On a uniform time grid the design is a geometric sequence, so one scan shares closed-form Gram matrices. A nonuniform grid builds an explicit design and calls `numpy.linalg.lstsq`. A singular system returns `status="failed"` with a reason that starts `profile_lstsq_failed:`.

After the grid, `scipy.optimize.minimize_scalar` refines `log(τ)` inside the same bounds (`xatol=1e-5`). A failed refinement keeps the best grid point.

## Key files

`ringdownanalysis/q_profile.py`. The uniform-grid algebra is in `ringdownanalysis/_gridfit.py`.
