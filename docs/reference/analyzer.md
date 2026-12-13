# Single-record analysis

`RingDownAnalyzer` is the path that fills every Q field and then selects one. Give it arrays or a phasemeter file. Read `Q_selected_valid` before quoting `Q_selected`.

## Goal

Run the coherent fits, the profile, the envelope, and segmented demodulation on one record, and attach a plug-in frequency uncertainty.

## Scope

In: `RingDownAnalyzer.analyze_array`, `analyze_file`, `q_sensitivity`, `estimate_tau`, `estimate_tau_with_status`, `crop_data_to_tau`, and `estimate_noise_parameters`.

Out: batch tables and Monte Carlo. The estimator math is in the notes linked from the [overview](index.md).

## Behavior

`RingDownAnalyzer(nls_estimator=None, dft_estimator=None, q_profile_estimator=None, demod_estimator=None)` builds the missing pieces as `NLSFrequencyEstimator(tau_known=None)`, `DFTFrequencyEstimator(window="rect")` (zero-pad factor 4), `ProfileQEstimator()`, and `SegmentedDemodEstimator()`.

### Inputs

`analyze_array(t=None, data=None, fs=None, *, time_col=0, data_col=1, max_tau_multiplier=3.0, detrend=None, initial_params=None, tau_init=None, max_nfev=None, ftol=None, xtol=None, gtol=None)` returns a dictionary.

`data` is required. It may be a one-dimensional array, a pandas Series, or a DataFrame. A DataFrame uses `time_col` and `data_col` (index or name; defaults are the first and second columns). Pass `t`, or pass `fs` so time is `arange(N) / fs`. Omitting both raises `ValueError`.

Time must be strictly increasing and nearly uniform: each interval within a relative tolerance of `5e-3` of the median interval (absolute floor `1e-12`). The returned time starts at 0, and `fs` is `1 / median(dt)` hertz. A nonuniform axis raises `ValueError`. The signal must be one-dimensional, length at least 2, and finite.

`detrend="constant"` subtracts the mean. `detrend=None` leaves the array alone. Any other string raises `ValueError`. File loading already removes a constant from the phase, so `analyze_file` does not take `detrend`.

`max_tau_multiplier` must be positive and finite. It is the crop length in units of the decay-time estimate. The default is 3.

`initial_params` is `(f0, phi, A0, c)` and skips the FFT seed. `tau_init` is a decay-time seed in seconds. `max_nfev`, `ftol`, `xtol`, and `gtol` are forwarded to the NLS solves. Inside `estimate_tau` the defaults are `max_nfev=150` and tolerances `1e-8`, which is a tighter evaluation budget than `NLSFrequencyEstimator.estimate_full` (500).

`analyze_file(filepath, max_tau_multiplier=3.0, *, initial_params=None, tau_init=None, max_nfev=None, ftol=None, xtol=None, gtol=None)` loads the file with `RingDownDataLoader.load` and returns the same dictionary plus `filename`, `type` (`"CSV"` or `"MAT"`), and `V2`. A missing file raises `FileNotFoundError`. A bad format or a bad table raises `ValueError`.

```python
import numpy as np
from ringdownanalysis import RingDownAnalyzer, RingDownSignal

signal = RingDownSignal(f0=50.0, fs=500.0, N=2000, A0=1.0, snr_db=60.0, Q=np.pi * 50.0)
t, x, _phi0 = signal.generate(rng=np.random.default_rng(7))
result = RingDownAnalyzer().analyze_array(t=t, data=x)
print(result["f_nls"], result["Q_selected"], result["Q_selected_valid"])
```

### What the pipeline does

1. Seed frequency and decay time. `estimate_tau_with_status` fits `A0`, `f`, phase, `τ`, and a constant on the full record. On optimizer or sanity-check failure, `tau_est` is the seed and `tau_est_fit_success` is `False`. `estimate_tau` returns only that number.
2. Measure a pre-crop envelope. If that envelope decay is identifiable (positive and no longer than the record) and disagrees with `tau_est` by more than a factor 3, the crop uses the envelope decay. `tau_crop_source` is then `"envelope_tau_disagreement_fallback"`.
3. Run segmented demodulation on the uncropped record. `coherence_gate_fired` is `True` when `coherence_ratio_lower` is greater than `0.01`.
4. Crop to `max_tau_multiplier * tau_crop` seconds, and never shorter than an identifiable envelope decay. The crop also refuses to return fewer than 1000 samples: `crop_data_to_tau(..., min_samples=1000)` gives the original arrays back, and the pipeline does the same if the crop is still shorter than 1000. `crop_data_to_tau` raises `ValueError` when `tau_est` is non-positive or non-finite, or when `max_tau_multiplier` is not a positive finite float.
5. On the crop, `estimate_full` runs for NLS and for DFT.
6. Profile Q on the uncropped record, at the NLS frequency when that frequency is positive, otherwise the DFT frequency. The profile's `tau_init` is the envelope decay when the envelope fit is valid, otherwise `tau_est`.
7. Gate the coherent Q values. A fired coherence gate sets NLS, DFT, and a previously valid profile to `valid=False`, clears the quoted Q, and appends `nls_coherence_gate_drift`, `dft_coherence_gate_drift`, or `coherence_gate_drift`. A profile Q that disagrees with the envelope slope is cleared the same way, with reason `envelope_mismatch` and status `"warning"`. `Q_profile_raw` keeps the profile's original finite Q.
8. Estimate noise on the crop and evaluate the frequency CRLB formula. Select `Q_selected` from the dictionary.

`Q_nls` and `Q_dft` are filled only when that assessment is clean. The raw optimizer products stay in `Q_nls_raw` and `Q_dft_raw`. An assessment is invalid when the fit failed, used a fallback, produced a non-positive tau or Q, hit a tau bound, or when raw Q exceeds five times `Q_pre_crop` (`Q_pre_crop = π f_nls tau_est`). It is a warning, and the quoted Q is still cleared, when raw Q is more than twice or less than half of `Q_pre_crop`, when `tau_est_low_confidence` is set, or when the fit window is shorter than the fitted tau. `tau_est_low_confidence` is true when the decay seed was a half-record fallback, when the record is shorter than `tau_est`, when `tau_est` sits on a bound, when the crop trusted the envelope instead, or when the full-record tau fit failed.

### Fields worth reading

Frequencies are hertz. Decay times are seconds. Q values are dimensionless. `T` is the last timestamp in seconds (`t[-1]`), which is `(N - 1) / fs` on a uniform grid that starts at 0.

| Field | Meaning |
|-------|---------|
| `f_nls`, `f_dft`, `f_profile`, `f_demod` | Frequencies from NLS, DFT, the profile's fixed frequency, and the mean demod frequency. |
| `tau_est`, `tau_nls`, `tau_dft`, `tau_profile`, `tau_demod`, `tau_envelope` | Decay times. `tau_est` is the full-record NLS decay, or its seed after a failed fit. |
| `tau_est_fit_success` | `False` when `tau_est` is the seed. |
| `Q_selected`, `Q_selected_valid`, `Q_selected_source`, `Q_selected_regime`, `Q_selected_status`, `Q_selected_reasons` | The recommendation from [selection](selection.md). |
| `Q_demod`, `Q_demod_valid`, `Q_demod_status`, `Q_demod_ci95`, `Q_demod_drift_hz`, `coherence_ratio`, `coherence_gate_fired` | Segmented-demodulation outputs. `Q_demod_ci95` is a `(low, high)` pair or `None`. |
| `Q_profile`, `Q_profile_valid`, `Q_profile_status`, `Q_profile_ci95`, `Q_profile_lower_limit_95`, `Q_profile_upper_limit_95`, `Q_profile_raw` | Profile outputs after the analyzer gates. |
| `Q_envelope`, `Q_envelope_valid`, `Q_envelope_candidate_agrees` | Envelope slope and whether it matches the candidate Q. |
| `Q_nls`, `Q_dft`, `Q_nls_raw`, `Q_dft_raw`, `Q_nls_status`, `Q_dft_status`, `Q_nls_reasons`, `Q_dft_reasons` | Coherent Q after the validity rules, and the raw products. |
| `plugin_crlb_std_f`, `uncertainty_std_f`, `crlb_std_f` | The same plug-in frequency standard deviation in hertz. `crlb_std_f` is an alias (`crlb_std_f_is_alias` is `True`). |
| `uncertainty_valid` | `True` when the noise fit succeeded, the plug-in value is finite and positive, and the cropped NLS fit succeeded. |
| `A0_est`, `sigma_est`, `sigma_mle_est`, `noise_dof` | Noise-model amplitude, `sqrt(RSS / (N - 3))`, `sqrt(RSS / N)`, and `N - 3`. |
| `fs`, `N`, `N_crop`, `T`, `T_crop` | Sample rate, lengths, and end times. |
| `t`, `data`, `t_crop`, `data_cropped` | The arrays that were fit. |

`estimate_noise_parameters(data_cropped, t_crop, tau_model, f_model)` fixes frequency and decay and solves a linear model for cosine amplitude, sine amplitude, and a constant. It needs at least four samples, a positive finite `tau_model`, and a non-negative finite `f_model`, or it raises `ValueError`. A singular design falls back to the standard deviation of the last 20 percent of the crop (method `"tail_std_fallback"`, `success=False`). The primary method string is `"fixed_frequency_tau_linear_lstsq"`.

The dictionary also carries the profile grids (`Q_profile_tau_grid`, `Q_profile_q_grid`, `Q_profile_delta`), demod segment arrays (`Q_demod_t_mid`, `Q_demod_f_seg`, `Q_demod_amplitude`, `Q_demod_decay_mask`), and the envelope window arrays. `Q_demod_result` is the `SegmentedDemodResult`.

### Window sensitivity

`q_sensitivity(t, data, *, start_offsets, durations, max_tau_multipliers=None, detrend=None, ...)` runs `analyze_array` once per start, duration, and multiplier. Starts are seconds from the first sample and must be non-negative. Durations must be positive. The default multiplier list is `[3.0]`. A window with fewer than two samples raises `ValueError`.

Each returned dictionary is a flat record: `start_offset`, `duration`, `max_tau_multiplier`, the tau and frequency diagnostics, and the Q validity fields for NLS, DFT, profile, and envelope. It does not include `Q_selected` or the demod Q fields.

```python
records = RingDownAnalyzer().q_sensitivity(
    t,
    x,
    start_offsets=[0.0],
    durations=[4.0],
    max_tau_multipliers=[3.0],
)
print(records[0]["Q_profile_status"], records[0]["f_nls"])
```

`t` and `x` are the arrays from the example above. The window covers that 4-second record.

## Key files

`ringdownanalysis/analyzer.py`.
