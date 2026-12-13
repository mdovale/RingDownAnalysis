# Plotting

The plot helpers draw Monte Carlo error histograms and one envelope overlay. Importing `ringdownanalysis` already applies the style: 150 dpi, 8 pt labels, and the color cycle from `get_default_rc` in `ringdownanalysis/plots.py`.

## Goal

Plot the dictionaries that `MonteCarloAnalyzer` and `RingDownAnalyzer` already return.

## Scope

In: `plot_individual_results`, `plot_aggregate_results`, `plot_performance_comparison`, `plot_q_individual_results`, `plot_q_performance_comparison`, and `plot_q_envelope_overlay`.

Out: a general plotting API. Axes labels and titles are fixed by these functions.

## Behavior

The Monte Carlo plots read a dictionary with the keys `run` returns.

`plot_individual_results(results, ax=None, figsize=None, dpi=None, *args, **kwargs)` draws two density histograms, NLS on top and DFT below, of `errors_nls` and `errors_dft` in hertz. Vertical lines mark zero and `± crlb_std`. The titles use `stats["nls"]["std"]` and `stats["dft"]["std"]`. Pass an array of two axes, or leave `ax=None` to create a figure of size `(6.5, 4.66)` inches. A single axes raises `ValueError`.

`plot_aggregate_results` overlays the two error histograms and draws a box plot of the same errors underneath. It also requires an array of two axes when `ax` is set. The figure size default is `(6.5, 4.66)`.

`plot_performance_comparison` draws the two standard deviations against `crlb_std` and the ratios `crlb_std / std`. The standard-deviation axis is logarithmic. The default figure size is `(6.5, 3)` with two axes side by side. `stats["nls"]["std"]` and `stats["dft"]["std"]` must be nonzero because they are used as divisors.

`plot_q_individual_results` and `plot_q_performance_comparison` do the same for `errors_q_nls`, `errors_q_dft`, `crlb_std_q`, and `stats["q_nls"]` / `stats["q_dft"]`. Q errors are dimensionless (`Q_hat - Q`). If both Q error arrays are missing or empty, the function draws a single axes that says the Q data are absent and returns that axes. `plot_q_performance_comparison` does the same when `crlb_std_q` is missing or non-finite, with the text "No Q-CRLB data available". When the arrays and the bound are present, pass two axes or accept the default `(6.5, 4.66)` or `(6.5, 3)` figure. A zero Q standard deviation is drawn with efficiency 0. Histogram bin counts are 30. Extra `*args` and `**kwargs` are forwarded to the histogram or bar call.

Each function returns the axes it drew.

```python
import matplotlib.pyplot as plt
import numpy as np
from ringdownanalysis import plot_aggregate_results

errors_nls = np.array([-0.01, 0.0, 0.02, -0.005])
errors_dft = np.array([0.03, -0.02, 0.01, 0.0])
results = {
    "errors_nls": errors_nls,
    "errors_dft": errors_dft,
    "crlb_std": 0.01,
    "stats": {
        "nls": {"std": float(np.std(errors_nls, ddof=1))},
        "dft": {"std": float(np.std(errors_dft, ddof=1))},
    },
}
axes = plot_aggregate_results(results)
plt.close("all")
```

### Envelope overlay

`plot_q_envelope_overlay(ax, result, q_source="best", *, max_points=20000, data_kwargs=None, envelope_kwargs=None, fit_kwargs=None, candidate_kwargs=None)` draws on the axes you pass. `ax` is required.

`result` needs `t` and `data`. `q_source` selects the overlaid decay:

| `q_source` | Q field | Frequency field |
|------------|---------|-----------------|
| `"best"` | first positive finite among `Q_profile`, `Q_nls`, `Q_dft`, `Q_envelope`, `Q_nls_raw` | the paired frequency, or `f_profile` / `f_nls` / `f_dft` |
| `"profile"` | `Q_profile`, then `Q_profile_raw` | `f_profile` |
| `"nls"`, `"dft"`, `"nls_raw"`, `"dft_raw"`, `"envelope"` | the matching Q field | the paired frequency |

Any other `q_source` raises `ValueError`. A missing positive frequency raises `ValueError`. The overlay calls `q_envelope_diagnostic` and raises `ValueError` when that diagnostic has no windows, with the diagnostic reasons in the message.

The time series is drawn in seconds. The envelope, the log-linear fit, and the candidate exponential are drawn above and below the median of `data`. A candidate that disagrees with the measured slope is drawn dashed, and its label includes the mismatch factor. At most `max_points` samples of the raw series are plotted. The style dictionaries update the default line styles. The function returns `ax`.

```python
from ringdownanalysis import plot_q_envelope_overlay

fs = 500.0
t = np.arange(2000) / fs
x = np.exp(-t / 1.0) * np.cos(2.0 * np.pi * 50.0 * t)
fig, ax = plt.subplots()
plot_q_envelope_overlay(
    ax,
    {"t": t, "data": x, "Q_envelope": np.pi * 50.0, "f_profile": 50.0},
    q_source="envelope",
)
plt.close(fig)
```

`Q_envelope` is the candidate quality factor and `f_profile` supplies the frequency in hertz. The series is a 50 Hz tone with a 1-second decay.

## Key files

`ringdownanalysis/plots.py`.
