"""Cross-session test-time adaptation on BNCI 2014-001 (BCI Competition IV 2a).

Train on session 1 (T), test on session 2 (E) streamed in time order.

Part A - natural order: no adaptation, offline static re-centring (Zanini),
offline Euclidean alignment, and the adaptive running reference for a sweep of
memories mu, both update orders, three geometries and a windowed variant.

Part B - the block-structure phenomenon: session 2 is re-ordered into
contiguous class blocks of B trials (each class keeps its own temporal order,
so slow drift is preserved). For every (B, mu) we measure the adaptation gain
over the fixed reference. We also run the memory chosen by
``recommend_memory`` from the (known) protocol block length.

Run:  python experiments/bnci2014_001.py --data-dir D:/data --subjects 1-9
Outputs: results/*.csv (raw), then ``python experiments/make_report.py``.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA

from eegdrift import (
    AdaptiveTangentSpace,
    EuclideanAlignment,
    FixedTangentSpace,
    StaticRecentering,
    block_structure_report,
    median_block_duration,
    recommend_memory,
    reorder_into_blocks,
    shrinkage_covariance,
)
from eegdrift.datasets import load_bnci2014_001

ROOT = Path(__file__).resolve().parents[1]
MEMORIES = [1, 2, 4, 8, 16, 32, 64, 128, 256, np.inf]
BLOCKS = [1, 2, 4, 8, 16, 36, 72]


def parse_subjects(s):
    out = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def get_covs(subject, data_dir, cache_dir):
    cache = Path(cache_dir) / f"A{subject:02d}_covs.npz"
    if cache.exists():
        z = np.load(cache)
        return {k: z[k] for k in z.files}
    d = load_bnci2014_001(subject, path=data_dir)
    out = {}
    for s in ("T", "E"):
        out[f"C{s}"] = shrinkage_covariance(d[s]["X"], "lw")
        out[f"y{s}"] = d[s]["y"]
        out[f"t{s}"] = d[s]["times"]
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, **out)
    return out


def lda():
    return LDA(solver="lsqr", shrinkage="auto")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=None, help="folder that holds/receives BNCI2014_001/")
    ap.add_argument("--cache-dir", default=str(ROOT / ".cache"))
    ap.add_argument("--subjects", default="1-9")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--out", default=str(ROOT / "results"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(exist_ok=True)
    nat_rows, blk_rows = [], []
    t0 = time.time()
    for sub in parse_subjects(args.subjects):
        D = get_covs(sub, args.data_dir, args.cache_dir)
        CT, yT, CE, yE, tE = D["CT"], D["yT"], D["CE"], D["yE"], D["tE"]

        # shared classifier for fixed / static / adaptive: trained on session-1
        # features re-centred at the session-1 Riemannian mean
        base = FixedTangentSpace().fit(CT)
        clf = lda().fit(base.transform(CT), yT)

        def acc_with(transformer, C, y):
            return float(clf.score(transformer.transform(C), y))

        fixed_acc = acc_with(base, CE, yE)
        static_acc = acc_with(StaticRecentering().fit(CT), CE, yE)
        ea = EuclideanAlignment()
        clf_ea = lda().fit(ea.fit_transform(CT), yT)
        ea_acc = float(clf_ea.score(ea.transform(CE), yE))

        tau_nat = median_block_duration(yE)
        tau_nat_s = median_block_duration(yE, tE)
        rec_nat = recommend_memory(yT)  # from the calibration session's label order
        nat_rows += [
            (sub, "fixed (no adaptation)", "-", "-", fixed_acc),
            (sub, "static re-centring (offline)", "-", "-", static_acc),
            (sub, "Euclidean alignment (offline)", "-", "-", ea_acc),
        ]
        for metric in ("riemann", "logeuclid", "euclid"):
            # classifier trained on session-1 features centred at that geometry's mean
            bm = FixedTangentSpace(metric).fit(CT)
            clf_m = lda().fit(bm.transform(CT), yT)
            for mu in MEMORIES:
                for order in ("predict-then-update", "update-then-predict"):
                    if metric != "riemann" and order != "predict-then-update":
                        continue
                    ats = AdaptiveTangentSpace(memory=mu, metric=metric, update_order=order).fit(CT)
                    nat_rows.append((sub, f"adaptive-{metric}", mu, order,
                                     float(clf_m.score(ats.transform(CE), yE))))
        for W in (16, 64, 128):
            ats = AdaptiveTangentSpace(memory=W, kind="windowed").fit(CT)
            nat_rows.append((sub, "adaptive-riemann-windowed", W, "predict-then-update",
                             acc_with(ats, CE, yE)))
        ats = AdaptiveTangentSpace(memory=rec_nat).fit(CT)
        nat_rows.append((sub, "adaptive-riemann (recommended mu)", round(rec_nat, 2),
                         "predict-then-update", acc_with(ats, CE, yE)))
        print(f"S{sub}: natural order tau_blk={tau_nat:g} trials ({tau_nat_s:.1f}s) "
              f"fixed={fixed_acc:.3f} static={static_acc:.3f} EA={ea_acc:.3f} "
              f"[{time.time() - t0:.0f}s]", flush=True)

        # ---------------- Part B: block-structured streams
        for B in BLOCKS:
            for seed in range(args.seeds):
                idx = reorder_into_blocks(yE, B, rng=1000 * sub + seed)
                C, y = CE[idx], yE[idx]
                tau = median_block_duration(y)
                rec = recommend_memory(y)  # protocol block length is known by design
                for tag, m in [("grid", mu) for mu in MEMORIES] + [("recommended", rec)]:
                    ats = AdaptiveTangentSpace(memory=m).fit(CT)
                    a = acc_with(ats, C, y)
                    risk = block_structure_report(y, m, warn=False).risk
                    blk_rows.append((sub, B, seed, tau, tag, m, risk, a, fixed_acc, static_acc,
                                     a - fixed_acc))
        print(f"S{sub}: block sweep done [{time.time() - t0:.0f}s]", flush=True)

    with open(out / "natural_order.csv", "w") as f:
        f.write("subject,method,memory,update_order,accuracy\n")
        for r in nat_rows:
            f.write(",".join(str(x) for x in r) + "\n")
    with open(out / "block_sweep.csv", "w") as f:
        f.write("subject,block_len,seed,tau_blk,mu_source,memory,risk,acc_adaptive,acc_fixed,"
                "acc_static,gain_vs_fixed\n")
        for r in blk_rows:
            f.write(",".join(str(x) for x in r) + "\n")
    print(f"wrote {out}  total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
