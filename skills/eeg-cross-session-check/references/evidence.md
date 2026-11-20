# Evidence: BNCI 2014-001 cross-session (auto-generated, do not edit)

Train on session 1, test on session 2 streamed in time order; 4-class motor imagery, chance 0.25. Shrinkage covariances (8-30 Hz, 0.5-2.5 s after cue), tangent space + shrinkage LDA. Gain = accuracy(adaptive) - accuracy(fixed training reference).

## Headline

On BNCI 2014-001 (9 subjects, session 1 → session 2, 3 random block orders per block length), 27 of the 28 (τ_blk, μ) cells with **μ ≤ τ_blk** lose accuracy on average: mean gain **-0.236** (97% of 756 subject×order×cell runs negative; worst cell -0.413). With **μ ≥ 4.5 τ_blk** (what `recommend_memory` returns) the mean gain is **+0.018** (3% negative). For μ ∈ {1, 2, 4, 8, 16, 32, 64, 128, 256} the sign of the gain flips from positive on interleaved streams (τ_blk = 1) to negative on blocked streams (τ_blk = 72).

## Gain by memory (columns) and tau_blk (rows); bold = mu <= tau_blk

| τ_blk (trials) | μ=1 | μ=2 | μ=4 | μ=8 | μ=16 | μ=32 | μ=64 | μ=128 | μ=256 | μ=inf | μ = recommended |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | **+0.003** | +0.031 | +0.033 | +0.027 | +0.023 | +0.019 | +0.019 | +0.016 | +0.017 | +0.025 | +0.034 (μ≈4) |
| 2 | **-0.120** | **-0.041** | +0.005 | +0.021 | +0.021 | +0.020 | +0.019 | +0.016 | +0.017 | +0.022 | +0.022 (μ≈9) |
| 4 | **-0.257** | **-0.159** | **-0.061** | -0.004 | +0.014 | +0.019 | +0.019 | +0.016 | +0.016 | +0.019 | +0.015 (μ≈18) |
| 8 | **-0.339** | **-0.277** | **-0.169** | **-0.072** | -0.013 | +0.010 | +0.013 | +0.016 | +0.016 | +0.015 | +0.011 (μ≈36) |
| 16 | **-0.375** | **-0.335** | **-0.266** | **-0.167** | **-0.072** | -0.019 | +0.009 | +0.016 | +0.016 | -0.001 | +0.010 (μ≈72) |
| 36 | **-0.403** | **-0.390** | **-0.350** | **-0.292** | **-0.201** | **-0.100** | -0.027 | +0.004 | +0.012 | -0.031 | +0.009 (μ≈161) |
| 72 | **-0.413** | **-0.404** | **-0.383** | **-0.352** | **-0.300** | **-0.212** | **-0.104** | -0.032 | -0.000 | -0.097 | +0.003 (μ≈323) |

## Natural trial order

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
