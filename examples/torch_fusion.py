"""PyTorch sketch: log-power conv decoder fused with an adaptive tangent-space branch.

This is a *minimal* re-implementation of the architecture idea in the paper
(conv log-power embedding + tangent-space features at a label-free running
reference, concatenated). It is not the paper's exact model or training
recipe, and its numbers are not the paper's.

Train on BNCI 2014-001 session 1, test on session 2 in time order, with the
tangent branch fed by (a) the fixed training reference and (b) the adaptive
running reference. The conv branch and classifier weights are identical in
(a) and (b); only the reference changes.

    pip install torch  (CPU wheel is enough)
    python examples/torch_fusion.py --data-dir D:/data --subjects 1,2
"""

from __future__ import annotations

import argparse

import numpy as np
import torch
from torch import nn

from eegdrift import AdaptiveTangentSpace, shrinkage_covariance
from eegdrift.datasets import load_bnci2014_001


class LogPowerConv(nn.Module):
    """Temporal filters -> spatial filters -> square -> mean-pool -> log (ShallowConvNet-like)."""

    def __init__(self, n_ch, n_filt=20, k=25, pool=75, stride=15):
        super().__init__()
        self.temporal = nn.Conv2d(1, n_filt, (1, k), bias=False)
        self.spatial = nn.Conv2d(n_filt, n_filt, (n_ch, 1), bias=False)
        self.bn = nn.BatchNorm2d(n_filt)
        self.pool = nn.AvgPool2d((1, pool), (1, stride))

    def forward(self, x):  # x: (n, ch, t)
        h = self.bn(self.spatial(self.temporal(x[:, None])))
        h = torch.log(torch.clamp(self.pool(h * h), min=1e-6))
        return h.flatten(1)


class Fusion(nn.Module):
    def __init__(self, n_ch, n_t, n_ts, n_cls=4, emb=64):
        super().__init__()
        self.conv = LogPowerConv(n_ch)
        with torch.no_grad():
            d = self.conv(torch.zeros(2, n_ch, n_t)).shape[1]
        self.conv_head = nn.Sequential(nn.Dropout(0.5), nn.Linear(d, emb), nn.ELU())
        self.ts_head = nn.Sequential(nn.Linear(n_ts, emb), nn.ELU())
        self.out = nn.Linear(2 * emb, n_cls)

    def forward(self, x, ts):
        return self.out(torch.cat([self.conv_head(self.conv(x)), self.ts_head(ts)], 1))


def run(subject, data_dir, memory, epochs, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    d = load_bnci2014_001(subject, path=data_dir)
    XT, yT, XE, yE = d["T"]["X"], d["T"]["y"], d["E"]["X"], d["E"]["y"]
    scale = XT.std()
    CT, CE = shrinkage_covariance(XT), shrinkage_covariance(XE)
    ats = AdaptiveTangentSpace(memory=memory)
    tsT = ats.fit_transform(CT)                      # train: static training reference
    mu_, sd_ = tsT.mean(0), tsT.std(0) + 1e-8
    ts_fixed = AdaptiveTangentSpace(memory=0).fit(CT).transform(CE)
    ts_adapt = ats.transform(CE)                     # test: causal running reference
    f = lambda a: torch.tensor((a - mu_) / sd_, dtype=torch.float32)  # noqa: E731
    xT = torch.tensor(XT / scale, dtype=torch.float32)
    xE = torch.tensor(XE / scale, dtype=torch.float32)
    model = Fusion(XT.shape[1], XT.shape[2], tsT.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    yt = torch.tensor(yT)
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(yt))
        for i in range(0, len(yt), 32):
            b = perm[i:i + 32]
            loss = nn.functional.cross_entropy(model(xT[b], f(tsT)[b]), yt[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        acc = {k: float((model(xE, f(v)).argmax(1).numpy() == yE).mean())
               for k, v in [("fixed reference", ts_fixed), (f"adaptive mu={memory:g}", ts_adapt)]}
    return acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--subjects", default="1,2")
    ap.add_argument("--memory", type=float, default=64)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.set_num_threads(4)
    for s in [int(x) for x in a.subjects.split(",")]:
        acc = run(s, a.data_dir, a.memory, a.epochs, a.seed)
        print(f"A{s:02d} " + "  ".join(f"{k}: {v:.3f}" for k, v in acc.items()), flush=True)


if __name__ == "__main__":
    main()
