# Batch analysis

`BatchRingDownAnalyzer` runs `RingDownAnalyzer.analyze_file` on many CSV and MAT files and builds summary tables. Aggregate Q prefers a valid segmented-demodulation estimate. Per-file `Q_selected` stays on each result dictionary.

## Goal

Collect one result dictionary per file, and summarize frequencies and Q across the set.

## Scope

In: `BatchRingDownAnalyzer`, `ProcessResult`, and the summary, consistency, and Q-statistic methods.

Out: the meaning of the per-file fields. Those are the [analyzer](analyzer.md) dictionary.

## Behavior

`BatchRingDownAnalyzer(analyzer=None, *, q_preference="demod")`. `q_preference` must be `"demod"` or `"profile"`. Anything else raises `ValueError` at construction and again if you pass a bad value into `calculate_q_factors` or `get_q_factor_statistics`.

`"demod"` uses a valid `Q_demod` when the result has one. When demod is missing or not valid, a valid `Q_profile` is used. `"profile"` skips the demod preference and uses a valid profile Q. Invalid and limit-only values are omitted unless `include_invalid=True`, in which case the raw profile Q, or the raw NLS Q, is kept and marked not valid. Results that have neither profile nor demod metadata fall back to `Q_nls`, or to `π f_nls τ` from `tau_nls`, `tau_model`, or `tau_est`.

`process_files(filepaths, verbose=True, n_jobs=None)` and `process_directory(directory, pattern="*", verbose=True, n_jobs=None)` return a `ProcessResult`.

- `n_jobs=None` or `1` runs in this process.
- `n_jobs=-1` uses every CPU.
- `n_jobs>1` uses that many processes.

A file that raises is recorded and the batch continues. `ProcessResult.results` (also `.successes`) holds the successful analyzer dictionaries, in input order for the parallel path as well. `failed_files` (also `.failures`) is a list of `(filepath, exception)`. `len`, iteration, and indexing follow the successes. `has_failures()` is `True` when any file failed. `process_files([])` clears `batch.results` and returns an empty `ProcessResult`.

`process_directory` resolves the directory, requires it to exist and to be a directory (`FileNotFoundError`, `NotADirectoryError`), and rejects a pattern that contains `..`, a slash, or a backslash (`ValueError`). It globs `{pattern}.csv` and `{pattern}.mat` inside that directory only, then calls `process_files`. The default pattern `"*"` therefore means every CSV and MAT file in the directory.

Successful results are also stored on `batch.results`.

```python
from ringdownanalysis import BatchRingDownAnalyzer

batch = BatchRingDownAnalyzer()
processed = batch.process_files(
    ["tests/fixtures/sample_ringdown.csv"],
    verbose=False,
)
print(len(processed), processed.has_failures())
print(processed[0]["f_nls"], processed[0]["Q_selected_status"])
```

The fixture is the short CSV in this repository. `Q_selected_status` tells you whether that short record supported a finite Q.

### Tables and statistics

`get_summary_table()` returns `{"data": [row, ...], "columns": [...]}` of raw numbers, or `{"data": [], "columns": []}` when nothing has been processed. Columns cover length, sample rate, the tau seeds and fits, both frequencies, the NLS and DFT Q flags, profile limits, demod Q and `coherence_ratio`, `coherence_gate_fired`, plateau flags, fit-success flags, and the plug-in frequency standard deviation in hertz (`Plugin bound std (Hz)`, from `uncertainty_std_f`). `Q_selected` is not a summary column. It remains on each result dict. A column `Q` appears only after `calculate_q_factors` has written `result["Q"]`.

`get_formatted_summary_table()` returns the same rows with display strings. Missing numbers become an em dash. Frequencies use six digits after the decimal. Q values use a `.2e` format.

`calculate_q_factors(*, include_invalid=False, q_preference=None)` writes `Q`, `Q_valid`, and `Q_status` onto each stored result and returns the list of Q values that were not `None`. `q_preference=None` uses the constructor value.

`get_q_factor_statistics(*, include_invalid=False, q_preference=None)` calls `calculate_q_factors` and returns `values`, `mean`, `std`, `min`, `max`, `range`, plus `n_total`, `n_valid`, `n_skipped`, `n_invalid`, `n_profile_limits`, and `include_invalid`. `std` is NumPy's default (divide by `N`). An empty batch returns `{}`. A batch with no accepted Q returns NaN moments and `n_valid=0`.

`consistency_analysis()` compares `f_nls` and `f_dft` across files. Pairwise differences are absolute frequency differences in hertz. The return includes `nls_statistics` and `dft_statistics` (`mean`, `median`, `std`, `min`, `max` of those differences), `nls_std_across_realizations` and `dft_std_across_realizations` (again divide-by-`N`), coefficients of variation `nls_cv` and `dft_cv`, spans, and ranges. An empty batch returns `{}`. One file yields empty pairwise arrays and NaN pairwise statistics.

`get_consistency_table()` and `get_formatted_consistency_table()` are DataFrame-ready rows: index, filename, both frequencies, deviation from each mean, the plug-in bound, and the NLS/DFT success flags.

`crlb_comparison_analysis()` returns `|f_nls - f_dft|` as `frequency_diffs`, the plug-in standard deviations as both `crlb_stds` and `plugin_crlb_stds`, and `ratios` equal to that difference divided by the plug-in standard deviation. Non-positive or non-finite bounds produce NaN ratios. `ratio_statistics` and `crlb_statistics` summarize the finite entries. The ratio is a consistency check against the plug-in diagnostic, not a formal test. An empty batch returns `{}`.

## Key files

`ringdownanalysis/batch_analyzer.py`.
