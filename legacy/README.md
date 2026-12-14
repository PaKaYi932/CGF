# `legacy/` — retained but not part of the released pipeline

These files are **not imported by anything** in `src/` or `tools/`, and none of them is reachable
from the four released configs. They are kept here only for provenance, not as working code.

| File | Origin | Why it is here |
|---|---|---|
| `ctm_qamnist.py` | CTM reference implementation (QAMNIST task) | Imports a `models.*` package that does not exist in this repository; unused |
| `ctm_rl.py` | CTM reference implementation (RL task) | Same |
| `ctm_sort.py` | CTM reference implementation (SORT task) | Same |
| `ff.py` | CTM reference implementation (feed-forward baseline) | Same |
| `lstm.py` | CTM reference implementation (LSTM baseline) | Same |
| `lstm_qamnist.py` | CTM reference implementation (LSTM + QAMNIST) | Same |
| `lstm_rl.py` | CTM reference implementation (LSTM + RL) | Same |
| `deform_align.py` | Early prototype of the offset-driven resampler | Superseded by the implementation inside `src/zoo/ctm/`; never imported |

## Notes

- **Do not import these files.** Everything under `legacy/` is excluded from the package layout on
  purpose: importing `ctm_*.py` / `lstm*.py` / `ff.py` would fail immediately because they depend on
  a top-level `models` package that only existed in the original CTM repository.
- The CTM machinery actually used by CGF lives in `src/zoo/ctm/` (`ctm.py`, `ctm_aligner.py`,
  `ctm_crop_align.py`, `ctm_geomattn.py`, `ctm_shiftnet.py`, `align_modulate.py`, `modules.py`).
- `deform_align.py` was an early standalone version of the same idea as
  `src/zoo/ctm/ctm_aligner.py`'s sampler, and is kept only as a record of that design step.
- If you want a smaller repository, this whole directory can be deleted without affecting training
  or evaluation.
