# Ring-down analysis reference

These notes describe the behavior in `ringdownanalysis/` and the tests that lock it. Where an older note disagrees with the code, the code wins.

Every quality factor in this package is `Q = π f τ`, with `f` in hertz and `τ` in seconds. Loaded Moku phasemeter phase is in cycles. The phase argument of `RingDownSignal.generate` is in radians.

## Goal

Give a caller one place to see what each public function computes, in which units, and which errors it raises.

## Scope

In: the names listed in `ringdownanalysis.__all__`.

Out:

- `ringdownanalysis._gridfit`, the private uniform-grid least-squares helpers
- `ringdownanalysis.legacy_ring_down_mc`, an unwired copy of the old function API
- the Sphinx tree, data-format note, investigations, presentations, and technical note kept under `docs/` and excluded from this site

## Behavior and conventions

`import ringdownanalysis` exports the classes and functions below and configures a `NullHandler` on the package logger, so library logs stay quiet until you call `configure_logging` or configure logging yourself. The import also applies the Matplotlib style, because the plot helpers are imported with the package.

`configure_logging(level=logging.INFO, format_string="%(asctime)s - %(name)s - %(levelname)s - %(message)s")` calls `logging.basicConfig`. That configures the root logger.

```python
import logging
from ringdownanalysis import configure_logging

configure_logging(level=logging.INFO)
```

A ring-down model used by the coherent fits is

`x(t) = A0 exp(-t/τ) cos(2π f t + φ) + c`

with `t` in seconds, `f` in hertz, and `φ` in radians. `c` is a constant offset.

## Algorithm

The single-record pipeline estimates a decay time, crops the tail, fits frequency with nonlinear least squares and with a DFT, profiles `log(τ)` at fixed frequency, measures an incoherent envelope, and demodulates the record in short segments. Selection then picks one Q, or withholds a finite Q. The notes below own those pieces.

## Key files

| Area | Note | Module |
|------|------|--------|
| Synthetic records | [signals.md](signals.md) | `ringdownanalysis/signal.py` |
| NLS and DFT frequency fits | [frequency-estimators.md](frequency-estimators.md) | `ringdownanalysis/estimators.py` |
| Segmented demodulation | [segmented-demodulation.md](segmented-demodulation.md) | `ringdownanalysis/demod.py` |
| Profile-likelihood Q | [profile-q.md](profile-q.md) | `ringdownanalysis/q_profile.py` |
| Envelope slope | [envelope.md](envelope.md) | `ringdownanalysis/q_envelope.py` |
| Which Q to quote | [selection.md](selection.md) | `ringdownanalysis/selection.py` |
| Amplitude-dependent damping | [nonlinear-damping.md](nonlinear-damping.md) | `ringdownanalysis/nonlinear.py` |
| Cramér-Rao bounds | [crlb.md](crlb.md) | `ringdownanalysis/crlb.py` |
| CSV and MAT loading | [data-loading.md](data-loading.md) | `ringdownanalysis/data_loader.py` |
| One record | [analyzer.md](analyzer.md) | `ringdownanalysis/analyzer.py` |
| Many files | [batch.md](batch.md) | `ringdownanalysis/batch_analyzer.py` |
| Monte Carlo | [monte-carlo.md](monte-carlo.md) | `ringdownanalysis/monte_carlo.py` |
| Figures | [plotting.md](plotting.md) | `ringdownanalysis/plots.py` |
| Function wrappers | the pages above | `ringdownanalysis/compat.py` |
