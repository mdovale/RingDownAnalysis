# RingDownAnalysis

A ring-down is an exponentially decaying sinusoid. This package estimates its frequency and its quality factor. Throughout the library the quality factor is

Q = π f τ

with frequency `f` in hertz and decay time `τ` in seconds. `Q` is dimensionless.

Real records often keep ringing because of ambient drive, and the resonance can drift while the amplitude falls. Coherent fits and incoherent envelope fits disagree in those cases. `RingDownAnalyzer` runs the estimators and fills `Q_selected`. Read `Q_selected_valid` before quoting that number.

## Install

```bash
pip install ringdownanalysis
```

The package needs Python 3.10 or newer, NumPy, SciPy, Matplotlib, pandas, tqdm, and joblib. Importing `ringdownanalysis` loads Matplotlib and applies the plotting style in `ringdownanalysis/plots.py` (150 dpi, 8 pt type).

## Worked example

This builds a 4-second ring-down at 50 Hz with decay time 1 second (`Q = π × 50`) and asks the analyzer for a frequency and a selected Q.

```python
import numpy as np
from ringdownanalysis import RingDownAnalyzer, RingDownSignal

signal = RingDownSignal(
    f0=50.0,
    fs=500.0,
    N=2000,
    A0=1.0,
    snr_db=60.0,
    Q=np.pi * 50.0,
)
t, x, _phi0 = signal.generate(rng=np.random.default_rng(7))
result = RingDownAnalyzer().analyze_array(t=t, data=x)
print(result["f_nls"])
print(result["Q_selected"], result["Q_selected_source"], result["Q_selected_valid"])
```

`f_nls` is the nonlinear least-squares frequency in hertz. `Q_selected` is the quality factor the selection rules accept, or `None`. `Q_selected_source` is `"profile"`, `"demod"`, or `"none"`. `Q_selected_valid` is the flag that says the number may be quoted. With this seed the NLS frequency is 50.000011 Hz and `Q_selected` is 157.085 from `"demod"`, with `Q_selected_valid` true. The true quality factor is π × 50 ≈ 157.080.

`signal.tau` is `Q / (π f0)` seconds. `signal.sigma` is the noise standard deviation implied by `snr_db`: the linear signal-to-noise ratio is `10^(snr_db/10) = A0² / (2 σ²)`.

The same record can be fit with the standalone estimators. Those calls, and the fields on `result`, are in the [reference](reference/index.md).

[Repository](https://github.com/mdovale/RingDownAnalysis) · [PyPI](https://pypi.org/project/ringdownanalysis/)
