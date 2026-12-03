# eegdrift

**Website: [eegdrift.vercel.app](https://eegdrift.vercel.app)**

**Label-free, causal cross-session EEG adaptation: +1.9 points of 4-class accuracy on BNCI 2014-001 (9/9 subjects better), and a rule that predicts when adaptation hurts. When the reference memory μ ≤ τ_blk, the class-block length, 27 of 28 settings lose accuracy, by up to 41 points.**

[![CI](https://github.com/EsmeAbha/eegdrift/actions/workflows/ci.yml/badge.svg)](https://github.com/EsmeAbha/eegdrift/actions/workflows/ci.yml)
![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)
![Python](https://img.shields.io/badge/python-3.10%E2%80%933.14-blue.svg)
![Paper](https://img.shields.io/badge/paper-provisionally%20accepted%20(J.%20Neural%20Eng.)-green.svg)

![Adaptation gain vs reference memory and class-block duration](docs/figures/gain_heatmap.png)

*Above: accuracy gain of label-free adaptation over no adaptation on real
cross-session EEG (BNCI 2014-001), for each reference memory μ (columns) and
each median class-block duration τ_blk of the test stream (rows). Blue means
adaptation helps and red means it hurts. Left of the black line μ ≤ τ_blk, and
`eegdrift` warns you.*

EEG decoders break across sessions, and recalibrating them costs labelled data.
`eegdrift` is a drop-in, **label-free** adapter for scikit-learn, pyRiemann and
PyTorch pipelines. It re-centres every covariance at a running Riemannian
reference estimated from the incoming EEG, and it ships **a diagnostic that
tells you, before you deploy, when that adaptation will hurt**.

## The rule (the headline)

A running reference with memory **μ** is a low-pass filter on the test stream.
Session drift is slow. Class structure often is not: cue-based protocols,
self-paced tasks and closed-loop use produce contiguous blocks of one class.

> **If μ ≤ τ_blk, the median contiguous single-class block duration, the
> reference tracks task state instead of session drift. Re-centring then
> removes the class signal and accuracy falls.**

`block_structure_report` computes τ_blk from the protocol, the calibration
session or logged events (no test labels needed), compares it with μ, and
warns. `recommend_memory` returns the smallest μ for which one block contributes
at most 20% of the reference (μ ≈ 4.5 τ_blk for exponential memory).

<!-- AUTO:HEADLINE -->
On BNCI 2014-001 (9 subjects, session 1 → session 2, 3 random block orders per block length), 27 of the 28 (τ_blk, μ) cells with **μ ≤ τ_blk** lose accuracy on average: mean gain **-0.236** (97% of 756 subject×order×cell runs negative; worst cell -0.413). With **μ ≥ 4.5 τ_blk** (what `recommend_memory` returns) the mean gain is **+0.018** (3% negative). For μ ∈ {1, 2, 4, 8, 16, 32, 64, 128, 256} the sign of the gain flips from positive on interleaved streams (τ_blk = 1) to negative on blocked streams (τ_blk = 72).
<!-- /AUTO:HEADLINE -->

## Install

```bash
pip install "git+https://github.com/EsmeAbha/eegdrift"            # core: numpy, scipy, scikit-learn
pip install "eegdrift[demo] @ git+https://github.com/EsmeAbha/eegdrift"   # + matplotlib for the figures
```

Not on PyPI yet; once released, `pip install eegdrift` will work.

## Usage (5 lines)

```python
from eegdrift import ShrinkageCovariances, AdaptiveTangentSpace, block_structure_report
from sklearn.pipeline import make_pipeline; from sklearn.linear_model import LogisticRegression
print(block_structure_report(calibration_labels, memory=64))      # warns if 64 <= tau_blk
clf = make_pipeline(ShrinkageCovariances(), AdaptiveTangentSpace(memory=64), LogisticRegression())
clf.fit(X_session1, y_session1); y_hat = clf.predict(X_session2_in_time_order)  # no labels used
```

`X` holds raw windows `(n_windows, n_channels, n_samples)`. If you already
have covariances (for example from `pyriemann.estimation.Covariances`), drop
`ShrinkageCovariances` and use `AdaptiveTangentSpace` in place of
`pyriemann.tangentspace.TangentSpace`.

From the shell (exits with status 2 when the risk is high, so it can gate CI):

```bash
eegdrift check --labels events.tsv --memory 64
eegdrift recommend --labels events.tsv
```

## What is in the box

| Component | What it does |
|---|---|
| `ExponentialReference(memory, metric)` | Running mean on the SPD manifold with exponential memory μ (in windows). `riemann` uses the geodesic step `M ← M #_α C`, `logeuclid` an exact EWMA of matrix logs, and `euclid` online Euclidean alignment. `memory=np.inf` gives the cumulative mean. |
| `WindowedReference(window, metric)` | Mean of the last W windows. Before the buffer fills, the training reference fills the missing slots. |
| `AdaptiveTangentSpace` | scikit-learn transformer. `transform` treats input as a time-ordered stream, with `predict-then-update` (default) or `update-then-predict` order. `partial_transform` and `partial_fit` support chunked online decoding. |
| `ShrinkageCovariances` | Ledoit–Wolf (per window) or fixed shrinkage covariances from raw windows. Matches `sklearn.covariance.ledoit_wolf`. |
| `FixedTangentSpace`, `StaticRecentering`, `EuclideanAlignment` | Baselines: no adaptation; Zanini et al. (2018) per-session Riemannian re-centring; He & Wu (2019) Euclidean alignment. The last two are **offline**: they see the whole test session first. |
| `block_structure_report`, `recommend_memory` | The τ_blk-versus-μ diagnostic. Takes labels, labels plus onsets in seconds, or a protocol `[(label, duration), ...]`. |
| `reorder_into_blocks`, `simulate_session` | Stress-test tools: re-order a real session into class blocks while keeping drift, or simulate drifting SPD streams. |
| `eegdrift.spd` | eigh-based matrix log, exp, sqrt and powers with eigenvalue clipping, AIRM distance and geodesics, and Karcher, log-Euclidean and Euclidean means. |
| `eegdrift.datasets` | A scipy-only loader for BNCI 2014-001 (no MNE or MOABB needed). |

## Real-data reproduction: BNCI 2014-001

These are 9 subjects, 22 EEG channels, 4-class motor imagery, and two sessions
recorded on different days. We train on session 1 and test on session 2, decoded
**in time order**. Features are 8–30 Hz, 0.5–2.5 s after the cue, Ledoit–Wolf
covariances and tangent space, with shrinkage LDA. The same classifier is used
for no adaptation, static re-centring and adaptive TTA; only the reference
changes.

```bash
python experiments/bnci2014_001.py --data-dir <folder>   # downloads ~770 MB once
python experiments/make_report.py                        # tables + figures + this README
```

### A. Natural trial order (τ_blk = 1 trial)

<!-- AUTO:NATURAL -->
| Method (session 1 → session 2, natural trial order) | Accuracy (mean ± sd) | Δ vs fixed | subjects better/worse |
|---|---|---|---|
| No adaptation (fixed session-1 reference) | 0.657 ± 0.168 | +0.000 | 0/0 |
| Static Riemannian re-centring (offline, whole session 2) | 0.680 ± 0.171 | +0.022 | 9/0 |
| Euclidean alignment (offline, whole session 2) | 0.679 ± 0.172 | +0.021 | 9/0 |
| Adaptive TTA, Riemannian, μ = 1 | 0.573 ± 0.127 | -0.084 | 0/9 |
| Adaptive TTA, Riemannian, μ = 4 | 0.651 ± 0.154 | -0.007 | 4/5 |
| Adaptive TTA, Riemannian, μ = 16 | 0.671 ± 0.168 | +0.013 | 8/1 |
| Adaptive TTA, Riemannian, μ = 64 | 0.676 ± 0.170 | +0.019 | 9/0 |
| Adaptive TTA, Riemannian, μ = 256 | 0.674 ± 0.169 | +0.017 | 9/0 |
| Adaptive TTA, Riemannian, μ = inf | 0.674 ± 0.165 | +0.017 | 8/0 |
| Adaptive TTA, μ = recommend_memory(session-1 labels) = 4.48 | 0.654 ± 0.153 | -0.003 | 4/5 |
| Adaptive TTA, μ = 64, update-then-predict | 0.676 ± 0.170 | +0.018 | 9/0 |
| Adaptive TTA, log-Euclidean, μ = 64 | 0.676 ± 0.169 | +0.018 | 9/0 |
| Adaptive TTA, Euclidean (online EA), μ = 64 | 0.676 ± 0.169 | +0.019 | 8/1 |
| Adaptive TTA, Riemannian, sliding window W = 64 | 0.672 ± 0.167 | +0.015 | 8/1 |
<!-- /AUTO:NATURAL -->

<details><summary>Per-subject accuracies</summary>

<!-- AUTO:PERSUBJECT -->
| Subject | fixed | static re-centring | EA | adaptive μ=64 | adaptive μ=1 |
|---|---|---|---|---|---|
| A01 | 0.781 | 0.799 | 0.792 | 0.792 | 0.628 |
| A02 | 0.417 | 0.444 | 0.434 | 0.438 | 0.392 |
| A03 | 0.837 | 0.875 | 0.878 | 0.865 | 0.726 |
| A04 | 0.608 | 0.639 | 0.642 | 0.615 | 0.549 |
| A05 | 0.448 | 0.462 | 0.465 | 0.469 | 0.399 |
| A06 | 0.500 | 0.507 | 0.507 | 0.507 | 0.490 |
| A07 | 0.719 | 0.740 | 0.740 | 0.750 | 0.583 |
| A08 | 0.778 | 0.809 | 0.809 | 0.799 | 0.670 |
| A09 | 0.830 | 0.844 | 0.840 | 0.851 | 0.722 |
<!-- /AUTO:PERSUBJECT -->

</details>

![Per-subject accuracy](docs/figures/natural_order.png)

### B. The phenomenon: gain flips sign when μ ≤ τ_blk

We re-order session 2 into contiguous class blocks of B trials. Each class
keeps its own temporal order, so slow drift is preserved; only the block
structure changes. Then we sweep μ. Cells give the mean gain over no adaptation
across subjects and random block orders. **Bold** cells have μ ≤ τ_blk.

<!-- AUTO:BLOCKS -->
| τ_blk (trials) | μ=1 | μ=2 | μ=4 | μ=8 | μ=16 | μ=32 | μ=64 | μ=128 | μ=256 | μ=inf | μ = recommended |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | **+0.003** | +0.031 | +0.033 | +0.027 | +0.023 | +0.019 | +0.019 | +0.016 | +0.017 | +0.025 | +0.034 (μ≈4) |
| 2 | **-0.120** | **-0.041** | +0.005 | +0.021 | +0.021 | +0.020 | +0.019 | +0.016 | +0.017 | +0.022 | +0.022 (μ≈9) |
| 4 | **-0.257** | **-0.159** | **-0.061** | -0.004 | +0.014 | +0.019 | +0.019 | +0.016 | +0.016 | +0.019 | +0.015 (μ≈18) |
| 8 | **-0.339** | **-0.277** | **-0.169** | **-0.072** | -0.013 | +0.010 | +0.013 | +0.016 | +0.016 | +0.015 | +0.011 (μ≈36) |
| 16 | **-0.375** | **-0.335** | **-0.266** | **-0.167** | **-0.072** | -0.019 | +0.009 | +0.016 | +0.016 | -0.001 | +0.010 (μ≈72) |
| 36 | **-0.403** | **-0.390** | **-0.350** | **-0.292** | **-0.201** | **-0.100** | -0.027 | +0.004 | +0.012 | -0.031 | +0.009 (μ≈161) |
| 72 | **-0.413** | **-0.404** | **-0.383** | **-0.352** | **-0.300** | **-0.212** | **-0.104** | -0.032 | -0.000 | -0.097 | +0.003 (μ≈323) |
<!-- /AUTO:BLOCKS -->

![Gain collapses onto mu/tau_blk](docs/figures/gain_vs_ratio.png)

## Honest reading of the results

- **On natural trial order the gain is small.** Causal adaptation with μ = 64
  trials adds +0.019 accuracy (9/9 subjects better). That is about the same as
  *offline* static re-centring (+0.022) and Euclidean alignment (+0.021), which
  see the whole of session 2 in advance. The point of `eegdrift` is not a big
  number on a shuffled benchmark. It matches the offline baselines online,
  without labels and without look-ahead, and it tells you when not to use it.
- **The big effect is the failure mode.** With μ ≤ τ_blk, 27 of 28 (τ_blk, μ)
  settings lose accuracy on average: −0.24 mean, and down to −0.41 on 4-class
  data where chance is 0.25. At μ ≈ τ_blk (τ_blk ≥ 2) the loss is −0.04 to −0.10. The
  curves collapse onto the single variable μ/τ_blk (second figure), which is
  the paper's claim, reproduced here on a public dataset.
- **Following the rule works on blocked streams.** `recommend_memory`
  (μ ≈ 4.5 τ_blk) gives a non-negative gain at every block length (+0.003 to
  +0.034).
- **The rule is necessary, not sufficient.** On the natural order, τ_blk = 1
  trial, so the rule allows μ ≈ 4.5. That gave −0.003 (4 subjects better, 5
  worse): very short memories are noisy, and a random class order has runs
  longer than its median. On this dataset, μ ≥ 16 trials was needed for a
  consistent gain. Treat about 16–64 trials as a practical floor. This floor
  was observed here, not derived.
- **The update order barely matters at μ = 64**: predict-then-update gives
  +0.019 and update-then-predict +0.018. Riemannian, log-Euclidean and
  Euclidean running means are within 0.001 of each other.
- **Infinite memory is not safe with long blocks** (−0.097 at τ_blk = 72),
  because the cumulative mean is dominated by the first block for a long time.

## Use it from coding agents

This repo is also an **Agent Skill** (`skills/eeg-cross-session-check/`, in the
open [agentskills.io](https://agentskills.io/specification) format) and a
**Claude Code plugin** with a `/eeg-adapt-check` command. The skill makes the
agent audit your pipeline: cross-session split, time order versus shuffling,
existing alignment, and window units. It then runs the τ_blk check and either
wires `AdaptiveTangentSpace` into your pipeline or tells you not to adapt.

**Claude Code** (plugin, with the skill and slash command):

```text
/plugin marketplace add EsmeAbha/eegdrift
/plugin install eegdrift@eegdrift
/eegdrift:eeg-adapt-check path/to/events.tsv 64
```

To install only the skill, copy `skills/eeg-cross-session-check/` to
`~/.claude/skills/` (user) or `.claude/skills/` (project).

**Codex CLI**: Codex reads skills from `.agents/skills/` (repo) and
`~/.agents/skills/` (user):

```bash
git clone https://github.com/EsmeAbha/eegdrift /tmp/eegdrift
mkdir -p ~/.agents/skills && cp -r /tmp/eegdrift/skills/eeg-cross-session-check ~/.agents/skills/
```

Or ask Codex: `$skill-installer install the eeg-cross-session-check skill from github.com/EsmeAbha/eegdrift`.

**Cursor**: Cursor loads Agent Skills from `.cursor/skills/`, `.agents/skills/`
(project) and `~/.cursor/skills/`, `~/.agents/skills/` (user). It also reads
`.claude/skills/` and `.codex/skills/`:

```bash
mkdir -p .cursor/skills && cp -r /tmp/eegdrift/skills/eeg-cross-session-check .cursor/skills/
```

The skill's script (`scripts/check_stream.py`) needs only numpy, so the check
works before `eegdrift` is installed.

## How it compares

| | Label-free online adaptation | Causal (no look-ahead) | Says when adaptation will hurt | sklearn API |
|---|---|---|---|---|
| **pyRiemann** (`TangentSpace`, `transfer.TLCenter`, RPA) | Offline per-domain re-centring/stretching | Re-centring uses the whole target domain | – | ✓ |
| **MOABB** | Benchmarking framework, not an adapter | – | – | – |
| Euclidean alignment (He & Wu 2019) | Offline per session | – | – | (in this repo) |
| Deep TTA (Tent, T3A, BN-adapt, EEG-specific variants) | ✓, by entropy or BN statistics | usually | – | – |
| **eegdrift** | ✓ running Riemannian / log-Euclidean / Euclidean reference | ✓ tested | ✓ `block_structure_report` | ✓ |

`eegdrift` uses pyRiemann's tangent-vector convention: the off-diagonal
entries are weighted by √2, and the tests check equality against pyRiemann
when it is installed. MOABB is the natural place to benchmark it further. The
loader here reads the same BNCI files without MNE.

## PyTorch

`examples/torch_fusion.py` is a small log-power convolutional decoder fused
with the adaptive tangent-space branch (the architecture idea in the paper,
not its exact model). Only the reference changes between the "fixed" and
"adaptive" test runs.

This was run on BNCI 2014-001 with all 9 subjects, 60 epochs, one seed, CPU torch 2.15 on Python 3.14 (`results/torch_fusion.txt`):

| | fixed reference | adaptive μ = 64 |
|---|---|---|
| mean 4-class accuracy | 0.649 | 0.665 |
| subjects better / worse | | 8 / 1 |

This is a single seed with no tuning, so read it as "the adapter plugs into a
deep model and does not break it", not as a benchmark.

## Limits

- τ_blk must come from somewhere other than the test labels: the protocol, the
  calibration session or event logs. For a self-paced or free-running BCI with
  unknown block structure, the rule tells you what to measure, not the answer.
- The rule is necessary, not sufficient. μ > τ_blk prevents the task-state
  failure, but a very short μ is still noisy (μ = 1–2 trials hurts even on
  interleaved streams). If drift is faster than about 4.5 τ_blk, no memory
  separates the two. `recommend_memory(..., drift_timescale=...)` warns.
- `memory=np.inf` is not automatically safe. The cumulative mean is dominated
  by the first block early in the stream (see the τ_blk = 72 row).
- Real-data evidence here is one dataset (BNCI 2014-001, cue-based motor
  imagery), one feature pipeline and re-ordered streams. The paper's cohorts,
  model and movement-intent task are not reproduced in this repo.
- Band-pass filtering in the demo loader is zero-phase over each continuous run
  (offline). Use a causal filter for closed-loop use.
- Not a medical device.

## Cite

If this is useful, please cite the paper (provisionally accepted, Journal of Neural Engineering) and the software. See
[`CITATION.cff`](CITATION.cff).

> Esm-E Moula Chowdhury Abha et al. *Adaptive tangent-space features for
> cross-session EEG movement-intent decoding under temporally structured test
> streams.* Journal of Neural Engineering (provisionally accepted). Paper code:
> [wshuv-o/calmnet](https://github.com/wshuv-o/calmnet).

## References

- Zanini P., Congedo M., Jutten C., Said S., Berthoumieu Y. (2018). Transfer learning: a Riemannian geometry framework with applications to brain–computer interfaces. *IEEE TBME* 65(5).
- He H., Wu D. (2019). Transfer learning for brain–computer interfaces: a Euclidean space data alignment approach. *IEEE TBME* 67(2).
- Rodrigues P. L. C., Jutten C., Congedo M. (2019). Riemannian Procrustes analysis: transfer learning for brain–computer interfaces. *IEEE TBME* 66(8).
- Tangermann M. et al. (2012). Review of the BCI Competition IV. *Front. Neurosci.* 6:55.
- Barachant A. et al. (2012). Multiclass brain–computer interface classification by Riemannian geometry. *IEEE TBME* 59(4).

MIT licensed. Contributions are welcome; see [CONTRIBUTING.md](CONTRIBUTING.md).
