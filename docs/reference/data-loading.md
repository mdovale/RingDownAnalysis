# Data loading

`RingDownDataLoader` reads Moku phasemeter exports. CSV and MAT files use the same columns: time in the first column, phase in the fourth. Time comes back in seconds, starting at 0. Phase comes back in cycles, with a constant removed.

## Goal

Turn one trusted phasemeter file into arrays the analyzer can fit.

## Scope

In: `RingDownDataLoader.load`, `load_csv`, and `load_mat`.

Out: choosing a window inside a large zipped Moku:Pro export. That path is outside this package.

## Behavior

Load files you trust. MAT files are read with `scipy.io.loadmat(..., struct_as_record=False)`.

`load(filepath, max_file_size_bytes=None)` picks the reader from the suffix. It returns `(t, data, V2, file_type)`.

- `t`: seconds, `t_raw - t_raw[0]`
- `data`: phase in cycles, after `scipy.signal.detrend(..., type="constant")`
- `V2`: the same treatment of column 9 (0-based index 8) when that column exists, otherwise `None`. CSV files always return `None`.
- `file_type`: `"CSV"` or `"MAT"`

`max_file_size_bytes=None` applies no size cap. Pass an integer to reject a larger file with `ValueError` (`File size (N bytes) exceeds maximum allowed ...`). A missing file raises `FileNotFoundError`. A suffix other than `.csv` or `.mat` raises `ValueError` (`Unsupported file format: ... Expected .csv or .mat`). The comparison is case-insensitive.

### CSV

`load_csv(filepath, max_file_size_bytes=None)` returns `(t, data)`.

The reader keeps column 0 (time, seconds) and column 3 (phase, cycles). The file needs at least four columns. Lines that start with `%` are comments. Blank leading lines are skipped. A leading header is skipped when its first field is `time`, `timestamp`, `t`, or `time_s`, or its fourth field is `phase`, `phase_cycles`, `signal`, or `data`. After numeric data begins, a bad row raises `ValueError`.

An empty file, a comments-only file, or a parse failure raises `ValueError` (`No valid data lines found in CSV file`). A non-finite time or phase sample raises `ValueError` naming the channel, the file, the value, and the row.

### MAT

`load_mat(filepath, max_file_size_bytes=None)` returns `(t, data, V2)`.

The file must contain `moku`, and `moku.data` must be a non-empty two-dimensional array with at least four columns. Time is column 0, phase is column 3. Column 8, when present, is `V2`. A missing `moku` or `data`, or a bad shape, raises `ValueError` (`Invalid MAT file structure: ...`). Non-finite time, phase, or `V2` raises `ValueError` the same way as CSV. An unreadable MAT file re-raises the SciPy exception.

```python
from ringdownanalysis import RingDownDataLoader

t, phase, v2, kind = RingDownDataLoader.load("tests/fixtures/sample_ringdown.csv")
```

That fixture is a short phasemeter-style CSV in this repository. `kind` is `"CSV"` and `v2` is `None`. `t[0]` is 0.

`RingDownAnalyzer.analyze_file` calls `load` with the default size limit, checks that the time base is nearly uniform, and fits `data`. `V2` is stored on the result and is not used in the frequency or Q fits.

## Key files

`ringdownanalysis/data_loader.py`.
