# Segmented demodulation

`SegmentedDemodEstimator` splits a record into short pieces, fits a tone in each piece, and reads the decay from the amplitudes. The pieces do not have to share one phase, so a slow frequency drift does not pull Q the way a single coherent fit does. The fit also estimates a late-time floor and keeps it out of the decay slope.

## Goal

Estimate one decay time, one Q, a drift diagnostic, and a table of Q versus amplitude, from a record that may not be phase-coherent.

## Scope

In: `SegmentedDemodEstimator`, `SegmentedDemodResult`, `AmplitudeBandQ`, and the public method `demodulate`.

Out: the selection rules that decide whether this Q is the one to quote, and the nonlinear damping fit that consumes the per-segment arrays. See [selection.md](selection.md) and [nonlinear-damping.md](nonlinear-damping.md).

## Behavior

`estimate(t, data, fs, *, f_init=None, amplitude_bands=None)` returns a `SegmentedDemodResult`.

`t` and `data` are one-dimensional arrays of equal length, in seconds and in signal units. They must be finite. `t` must be strictly increasing after it is shifted to start at 0. A uniform grid (samples on `k/fs`) takes a faster tone fit; a nonuniform grid is still accepted when it is strictly increasing. `fs` is the sample rate in hertz and must be positive and finite.

Length or shape mismatches, non-finite samples, a non-positive `fs`, and a time axis that is not strictly increasing raise `ValueError`. A record shorter than three samples returns `status="invalid"` and reason `demod_insufficient_samples` instead of raising.

`f_init` is a tone frequency in hertz. When it is omitted, non-finite, or non-positive, the estimator uses the same DFT initializer as `NLSFrequencyEstimator`. A frequency outside `(0, fs/2)` returns `status="invalid"` and reason `demod_frequency_unresolved`.

The search band around `f_init` is `± band_halfwidth_rel` (default 5 percent).

Constructor arguments, all keyword-only:

| Argument | Default | Role |
|----------|---------|------|
| `seg_duration` | `None` | Segment length in seconds. `None` targets `target_segments` segments. |
| `target_segments` | `96` | Aim when `seg_duration` is `None`. |
| `min_segments` | `8` | Fewest demodulated segments for any estimate. Must be at least 4. |
| `min_decay_segments` | `6` | Fewest segments in the decay region for a finite Q. Must be at least 3. |
| `min_cycles_per_segment` | `20` | Lower bound on cycles in a segment. |
| `min_samples_per_segment` | `100` | Lower bound on samples in a segment. |
| `band_halfwidth_rel` | `0.05` | Relative half-width of the frequency search. |
| `floor_threshold` | `3` | Decay keeps amplitudes above this multiple of the plateau. Must be greater than 1. |
| `min_amplitude_fraction` | `0.05` | Amplitude cutoff, as a fraction of the peak, when no plateau is found. |
| `plateau_flatness_ratio` | `1.5` | Quartile-median ratio used to call the late record flat. Must be greater than 1. |
| `n_bootstrap` | `200` | Residual block-bootstrap draws for the Q interval. |
| `bootstrap_seed` | `20260818` | Seed for that bootstrap. |
| `f_scan_points` | `21` | Frequencies per stage of the tone refinement. Must be at least 5. |

A bad `seg_duration`, `min_segments`, `min_decay_segments`, `floor_threshold`, `plateau_flatness_ratio`, or `f_scan_points` raises `ValueError` at construction.

Each segment is linearly detrended, seeded from a Hann-windowed spectrum, and refined by a three-parameter tone fit (cosine, sine, and a constant). The segment amplitude is the tone amplitude. `sigma_seg` is the residual standard deviation with three parameters removed.

The decay slope is fit to `log` of the floor-corrected amplitude, `sqrt(max(A² - floor², tiny))`. With a detected plateau, the floor is the late-time level and the decay mask keeps segments above `floor_threshold` times that level. With no plateau, the cutoff is `min_amplitude_fraction` times the largest segment amplitude and the floor used in the correction is 0.

`Q = π f_mean τ` with `τ = -1 / slope` and `f_mean` the mean segment frequency inside the decay mask. Both are in the usual units: hertz, seconds, dimensionless Q.

`drift_hz` is the change in segment frequency across the decay window (the fitted slope times the time span), in hertz. `coherence_ratio` is `|drift_hz| × τ`. `coherence_ratio_lower` is `max(0, |drift_hz| - 2 drift_hz_stderr) × τ`. The analyzer treats coherent fits as unusable when that lower value exceeds `0.01`.

`Q_ci95` is the 2.5 and 97.5 percentiles of bootstrap Q samples. The bootstrap redraws residual blocks of the log-amplitude fit. It is `None` when too few draws still decay, and the result status becomes `"warning"` with reason `demod_bootstrap_ci_unavailable`. A decay window shorter than `τ` sets status `"warning"` and reason `demod_decay_window_shorter_than_tau`. On a warning, `Q` and `tau` are still filled and `valid` is `False`.

`status="plateau_dominated"` and reason `demod_plateau_dominated_window` mean the window has no measurable free decay. `Q` is then `None`. Other failures (`demod_record_too_short`, `demod_insufficient_segments`, `demod_insufficient_decay_segments`, `demod_nondecaying_amplitude`) use `status="invalid"` and `Q is None`.

`q_vs_amplitude` is a list of `AmplitudeBandQ` (`amplitude_low`, `amplitude_high`, `amplitude_mid`, `n_segments`, `tau`, `Q`). Bands default to octaves of the raw segment amplitude, half-open on the top. A band with fewer than four decay segments, or a non-negative log slope, is omitted. Pass `amplitude_bands` as a list of `(low, high)` in signal units to choose the bands.

`f_pull_per_efold` is the slope of segment frequency versus `log(amplitude)` over the decay, in hertz per e-fold of amplitude. It is `None` when that log-amplitude span is 0.1 or less.

`demodulate(t, data, fs, *, f_init, seg_duration, uniform=None)` returns a two-dimensional array with one row `(t_mid, f, amplitude, sigma_resid)` per segment that demodulated. `t_mid` is seconds from the first sample. This is the per-segment step; `estimate` calls it and then fits the decay.

```python
import numpy as np
from ringdownanalysis import SegmentedDemodEstimator

fs = 500.0
t = np.arange(2000) / fs
x = np.exp(-t / 1.0) * np.cos(2.0 * np.pi * 50.0 * t)
demod = SegmentedDemodEstimator().estimate(t, x, fs, f_init=50.0)
print(demod.Q, demod.tau, demod.valid, demod.status, demod.coherence_ratio)
```

On this 4-second, 50 Hz, `τ = 1 s` record the segment length is at least `max(20/f, 100/fs) = 0.4` seconds, so the record yields enough segments for a finite Q.

## Algorithm

Segment length is at least `min_cycles_per_segment / f` and `min_samples_per_segment / fs`. When `seg_duration` is `None` it is also at least `duration / target_segments`. A record that cannot hold `min_segments` such pieces stops before the tone fits.

The log-amplitude line is a robust fit (a second pass drops outliers). `method` on a successful call is `"segmented_demodulation_floor_corrected_log_linear"`.

## Key files

`ringdownanalysis/demod.py`. The coherence threshold `0.01` is `COHERENCE_RATIO_THRESHOLD` in that module. The analyzer reads `coherence_ratio_lower` against it.
