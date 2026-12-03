---
name: eeg-cross-session-check
description: Audits an EEG/BCI decoding pipeline for cross-session drift and decides whether label-free test-time adaptation (a running Riemannian reference) will help or hurt, using the tau_blk-versus-memory rule. Use when the user works with EEG, BCI, motor imagery, covariance/tangent-space features, pyRiemann, MOABB, Euclidean alignment or re-centring, or asks why a decoder degrades across sessions or days, or how to adapt one without labels.
license: MIT
compatibility: Needs Python 3.10+ with numpy. Wiring adaptation into a pipeline needs the eegdrift package (pip install eegdrift, or from github.com/EsmeAbha/eegdrift).
metadata:
  author: Esm-E Moula Chowdhury Abha
  version: "0.1.0"
  repository: https://github.com/EsmeAbha/eegdrift
---

# EEG cross-session check

Label-free test-time adaptation (TTA) re-centres each EEG covariance at a
*running* reference estimated from the incoming test stream. It fixes slow
session drift, but **it backfires when the reference memory `mu` is at or below
the median contiguous single-class block duration `tau_blk`**. The reference
then follows the current class (task state) instead of the drift, and
re-centring wipes out the class signal. On BNCI 2014-001 this costs up to 0.41
accuracy (4-class); see `references/evidence.md`.

Your job: find out what the user's pipeline and test stream look like, run the
check, and give a concrete recommendation with code.

## Step 1: inspect the pipeline

Read the user's code and answer these. Quote file and line numbers.

1. **Features.** Covariance or tangent-space features (pyRiemann `Covariances`,
   `TangentSpace`, `MDM`), CSP, or a deep net on raw EEG? TTA in this skill
   applies to covariance-based features. For deep nets it applies to an
   auxiliary covariance/tangent branch, or to Euclidean alignment of the input.
2. **Train/test split.** Is the test data from a *different session/day/subject*
   than training? If it is a within-session random split, there is no drift to
   fix: say so and stop.
3. **Is the test data streamed in time order?** Look for shuffling
   (`shuffle=True`, `train_test_split`, `KFold(shuffle=True)`) applied to test
   epochs. A running reference needs real temporal order. Shuffled evaluation
   hides the block-structure problem and overstates TTA.
4. **Existing alignment.** Do they already re-centre per session
   (`pyriemann.transfer`, Zanini re-centring, Euclidean alignment)? Those are
   offline: they use the whole test session before decoding the first window,
   which an online BCI cannot do.
5. **Units.** What is one "window": a trial, or a sliding-window step (how many
   seconds)? Memory and `tau_blk` must be in the same units.

## Step 2: get the test-stream structure

`tau_blk` needs the class sequence *in time order*. At deployment you do not
have test labels, so use one of these (in order of preference):

- the protocol design (planned block or trial lengths, e.g. "30 s blocks");
- the calibration/training session's event sequence, if the protocol repeats;
- logged event markers (BIDS `events.tsv`, MNE annotations, MOABB metadata).

Write it to a file the script can read: `.npy`, `.txt` (one label per line),
or `.csv`/`.tsv` with a label column (`label`, `trial_type`, `y`) and an
optional `onset` column in seconds.

## Step 3: run the diagnostic

With only numpy available (no install needed):

```bash
python scripts/check_stream.py events.tsv --memory 64            # memory in windows
python scripts/check_stream.py events.tsv --memory 64 --window-step 0.5
python scripts/check_stream.py events.tsv --recommend
```

With the package installed (same rule, plus a JSON option):

```bash
eegdrift check --labels events.tsv --memory 64 [--json]
eegdrift recommend --labels events.tsv
```

```python
from eegdrift import block_structure_report, recommend_memory
print(block_structure_report(labels, memory=64, times=onsets))
mu = recommend_memory(labels)            # ~4.5 x tau_blk for exponential memory
```

Exit status 2 (or `risk == "high"`) means memory <= tau_blk.

## Step 4: recommend

Use the report to choose one of these:

| Situation | Recommendation |
|---|---|
| Within-session split, or no time order available | No TTA. Evaluate on a real later session first. |
| `risk == "high"` (mu <= tau_blk) | **Do not adapt at this memory.** Raise mu to `recommend_memory(...)`, or keep the fixed training reference. |
| `risk == "moderate"` | Raise mu to the recommendation. One block still dominates the reference. |
| `risk == "low"` and cross-session | Adapt with `AdaptiveTangentSpace(memory=mu)`, using the causal update order. |
| Drift faster than the recommended memory (`recommend_memory(..., drift_timescale=...)` warns) | No memory separates drift from task state. Prefer offline per-session re-centring if the use is offline, or supervised recalibration. |
| Long single-class blocks at the start of the stream | `memory=np.inf` is not safe either: the cumulative mean starts dominated by the first block. Use a finite recommended mu with the training reference as the start (`init="train"`, the default). |

Be honest about magnitude. On natural (interleaved) trial order, the measured
gain on BNCI 2014-001 is small: +0.019 accuracy at mu = 64 trials, about the
same as offline static re-centring (+0.022). The large effect is the *loss*
when mu <= tau_blk (mean -0.24, worst -0.41). The rule is necessary, not
sufficient: very short memories (mu < ~16 trials) were noisy even on
interleaved streams, so do not go below about 16 windows. Read
`references/evidence.md` before quoting numbers.

## Step 5: wire it in

Replace the tangent-space step. Keep the classifier.

```python
from sklearn.pipeline import make_pipeline
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from eegdrift import ShrinkageCovariances, AdaptiveTangentSpace, recommend_memory

mu = recommend_memory(calibration_labels)          # from protocol / calibration order
clf = make_pipeline(ShrinkageCovariances(),        # raw windows (n, ch, t) -> SPD
                    AdaptiveTangentSpace(memory=mu),  # label-free running reference
                    LDA(solver="lsqr", shrinkage="auto"))
clf.fit(X_session1, y_session1)
y_hat = clf.predict(X_session2_in_time_order)      # each call = one causal stream
```

For pyRiemann pipelines, swap `TangentSpace(metric="riemann")` for
`AdaptiveTangentSpace(memory=mu)`. It takes the same `(n, c, c)` covariances.
For online decoding in chunks, call `ats.reset()` once at session start,
then `ats.partial_transform(chunk)` for each new chunk (state carries over).

Checks to add for the user:

- evaluate on test windows **in time order**, never shuffled;
- report accuracy for no adaptation, the chosen mu, and a sweep of mu values
  (for example 4 to 256), so the user can see the curve;
- if there is block structure, re-order a held-out session into blocks
  (`eegdrift.reorder_into_blocks`) to stress-test the choice.

## Edge cases

- **Sliding windows**: tau_blk in windows = block seconds / step seconds.
  Overlapping windows inflate the count but not the rule.
- **Rest/idle class**: it counts as a class. Long rest blocks drive the
  reference too.
- **Two-class streams with alternating long blocks** are the worst case.
- **Very short sessions** (fewer windows than the recommended mu): the
  reference barely moves from the training reference. TTA is then close to no
  adaptation, which is safe but gains nothing.

## Citation

Chowdhury Abha, E. M. et al. "Adaptive tangent-space features for
cross-session EEG movement-intent decoding under temporally structured test
streams." *Journal of Neural Engineering* (provisionally accepted).
