# Q selection

`select_q_estimate` reads one analyzer result and returns the Q a caller should quote. Plateau-dominated windows produce no finite Q. A long or drifting record prefers segmented demodulation. A short coherent record prefers the profile Q. Two valid estimates that disagree by more than a factor 1.5 are withheld.

## Goal

Turn the several Q fields on a result dictionary into one recommendation.

## Scope

In: `select_q_estimate` and `QSelection`.

Out: the estimators that fill the dictionary. This function only reads keys.

## Behavior

`select_q_estimate(result, *, agreement_tolerance=1.5)` returns a `QSelection`.

`result` is a dictionary. Missing keys are treated as absent; the function does not raise for them. The fields it reads are `Q_demod_status`, `coherence_gate_fired`, `tau_demod`, `tau_envelope_precrop`, `tau_envelope`, `tau_est`, `T`, `Q_demod`, `Q_demod_valid`, `Q_profile`, `Q_profile_valid`, `Q_envelope`, and `Q_envelope_valid`.

`QSelection` fields:

| Field | Meaning |
|-------|---------|
| `Q` | Selected value, or `None`. |
| `source` | `"demod"`, `"profile"`, or `"none"`. |
| `regime` | `"coherent_short"`, `"long_or_drifting"`, `"plateau_dominated"`, or `"indeterminate"`. |
| `valid` | Whether `Q` may be quoted. |
| `status` | `"valid"`, `"warning"`, `"limit"`, or `"invalid"`. |
| `reasons` | Short strings. Empty when the selection is clean. |
| `agreement_ratio` | Largest max/min ratio between the chosen Q and another valid finite Q, or `None` when there is nothing to compare. |

Regime, in order:

1. `Q_demod_status == "plateau_dominated"` → `"plateau_dominated"`.
2. A true `coherence_gate_fired` → `"long_or_drifting"`.
3. Otherwise the decay time is the first positive finite value among `tau_demod`, `tau_envelope_precrop`, `tau_envelope`, and `tau_est`. If that decay time or `T` is missing, the regime is `"indeterminate"`.
4. `T <= 1.5 × τ` → `"coherent_short"`. A longer record is `"long_or_drifting"`.

`T` and `τ` are both in seconds. The factor 1.5 is `SHORT_RECORD_TAU_MULTIPLE`.

Selection:

- Plateau: `Q is None`, `source="none"`, `status="limit"`, reason `plateau_dominated_limits_only`.
- Short coherent record with a valid profile Q: use the profile value.
- Otherwise a valid demod Q.
- Otherwise a valid profile Q, including on a long record that has no usable demod estimate.
- Otherwise `Q is None`, `source="none"`, `status="invalid"`, reasons `no_trustworthy_estimator` and `demod_status_<status>`.

A value counts as valid here only when its `*_valid` flag is true and the number is finite and positive.

The chosen Q is then compared with every other valid finite Q, including a valid envelope Q. `agreement_ratio` is the worst of those max/min ratios. When it exceeds `agreement_tolerance` (default 1.5, `AGREEMENT_RATIO_TOLERANCE`), the returned `Q` is `None`, `valid` is `False`, `status` is `"warning"`, and `reasons` contains `cross_estimator_disagreement`. `source` still names the estimator that was chosen before the check.

```python
from ringdownanalysis import select_q_estimate

selection = select_q_estimate(
    {
        "T": 1000.0,
        "tau_demod": 300.0,
        "coherence_gate_fired": False,
        "Q_demod": 9000.0,
        "Q_demod_valid": True,
        "Q_demod_status": "valid",
        "Q_profile": None,
        "Q_profile_valid": False,
        "Q_envelope": 9100.0,
        "Q_envelope_valid": True,
    }
)
print(selection.Q, selection.source, selection.regime, selection.valid)
print(selection.agreement_ratio)
```

`T` is longer than `1.5 × 300`, the demod flag is valid, and `9100/9000` is inside 1.5, so the selection keeps the demod value.

`RingDownAnalyzer` calls this at the end of every analysis and copies the fields to `Q_selected`, `Q_selected_source`, `Q_selected_regime`, `Q_selected_valid`, `Q_selected_status`, `Q_selected_reasons`, and `Q_selected_agreement_ratio`.

## Key files

`ringdownanalysis/selection.py`.
