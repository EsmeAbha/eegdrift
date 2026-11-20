---
description: Check whether label-free test-time adaptation will help or hurt an EEG/BCI decoder (tau_blk vs reference memory)
argument-hint: "[labels-file] [memory]"
allowed-tools: Read, Grep, Glob, Bash(python:*), Bash(python3:*), Bash(eegdrift:*)
---

Use the `eeg-cross-session-check` skill from this plugin to audit the user's EEG/BCI pipeline.

Arguments: `$ARGUMENTS`. They are optional: a time-ordered labels/events file and a reference memory in windows.

1. Inspect the pipeline in the current project, following the skill's Step 1. Check the features, the cross-session split, time order versus shuffling, existing alignment, and the window units.
2. Find or build the time-ordered label/event sequence (Step 2). If a labels file was passed, use it.
3. Run the diagnostic with the skill's bundled script:
   `python "${CLAUDE_PLUGIN_ROOT}/skills/eeg-cross-session-check/scripts/check_stream.py" <labels-file> --memory <mu>`
   If no memory is known yet, run it with `--recommend`.
4. Report tau_blk, mu/tau_blk, the risk level and the recommended memory. Then give a clear yes, no or "change mu" verdict on adaptation.
5. If adaptation is advised, show the exact edit that wires `eegdrift.AdaptiveTangentSpace` into their scikit-learn or pyRiemann pipeline (Step 5). Do not apply it until the user agrees.
