# Contributing to eegdrift

Bug reports, new baselines, and evidence from other datasets are all welcome.
That includes evidence where adaptation *doesn't* help.

## Dev setup

```bash
python -m venv .venv && . .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest -q
```

Core dependencies stay at numpy, scipy and scikit-learn. Anything else
(matplotlib, pyRiemann, torch) is optional and must not be imported at
package import time.

## Ground rules

- **Causality is a contract.** Any estimator used at test time must pass the
  no-look-ahead test pattern in `tests/test_streaming.py`: changing window
  `j > i` must not change output `i`. Offline methods (static re-centring,
  Euclidean alignment) belong in `baselines.py` and must be labelled offline.
- **Labels never enter adaptation.** `transform`/`partial_transform`/`partial_fit`
  take no `y`.
- **Numbers in the README come from code.** Run
  `python experiments/bnci2014_001.py` then `python experiments/make_report.py`.
  Do not hand-edit text between `<!-- AUTO:... -->` markers.
- **Report losses.** If you add a dataset, include the subjects and settings where
  adaptation hurts.
- SPD maths goes through `eegdrift.spd` (eigh-based, eigenvalue-clipped). Do not
  use `scipy.linalg.logm`/`sqrtm` on covariances.

## Adding a reference estimator

Implement `reset(init)` and `update(C)`, and expose `reference_` and a `memory`
attribute in windows. Register it in `reference.make_reference`. Then add:
(1) a streaming-equals-batch test for infinite memory where one exists, and
(2) a causal test.

## Figures

Plots use the validated categorical/diverging palette constants at the top of
`experiments/make_report.py`. Keep blue = gain and red = loss.

## Releasing

Bump `version` in `pyproject.toml`, `src/eegdrift/__init__.py`, `CITATION.cff`,
`.claude-plugin/plugin.json` and the skill metadata together.
