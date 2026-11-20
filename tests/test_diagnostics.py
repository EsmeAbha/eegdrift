import warnings

import numpy as np
import pytest

from eegdrift import (
    BlockStructureWarning,
    block_durations,
    block_labels,
    block_structure_report,
    contiguous_blocks,
    median_block_duration,
    recommend_memory,
    reorder_into_blocks,
)


def test_contiguous_blocks():
    b = contiguous_blocks([0, 0, 1, 1, 1, 0, 2])
    assert [(int(l), s, e) for l, s, e in b] == [(0, 0, 2), (1, 2, 5), (0, 5, 6), (2, 6, 7)]
    assert contiguous_blocks([]) == []


@pytest.mark.parametrize("blk", [1, 3, 10, 40])
def test_known_tau_blk(blk):
    y = block_labels(400, 4, blk, rng=0)
    assert median_block_duration(y) == blk


def test_durations_with_times():
    y = [0, 0, 1, 1, 1, 0]
    t = np.arange(6) * 2.0  # one window every 2 s
    np.testing.assert_allclose(block_durations(y, t), [4.0, 6.0, 2.0])


def test_warns_when_memory_at_or_below_tau():
    y = block_labels(300, 2, 20, rng=1)
    with pytest.warns(BlockStructureWarning, match="track task state"):
        rep = block_structure_report(y, memory=20)
    assert rep.risk == "high" and rep.tau_blk == 20
    with pytest.warns(BlockStructureWarning):
        block_structure_report(y, memory=5)


def test_no_warning_for_long_memory():
    y = block_labels(300, 2, 5, rng=1)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        rep = block_structure_report(y, memory=200)
    assert rep.risk == "low"
    assert rep.ratio == 40
    assert "low" in str(rep).lower()


def test_moderate_band():
    y = block_labels(300, 2, 10, rng=1)
    rep = block_structure_report(y, memory=20, warn=False)
    assert rep.risk == "moderate"
    assert np.isclose(rep.current_block_weight, 1 - np.exp(-0.5))


def test_recommend_memory():
    y = block_labels(500, 3, 12, rng=2)
    mu = recommend_memory(y, max_block_weight=0.2)
    assert np.isclose(mu, 12 / -np.log(0.8))
    assert block_structure_report(y, mu, warn=False).risk == "low"
    assert np.isclose(recommend_memory(y, kind="windowed", max_block_weight=0.25), 48)
    with pytest.warns(BlockStructureWarning, match="cannot separate"):
        recommend_memory(y, drift_timescale=10)


def test_protocol_description_and_seconds():
    # protocol: 30 s blocks; memory 4 windows of 2 s = 8 s
    proto = [("rest", 30), ("left", 30), ("left", 30), ("right", 30)]
    rep = block_structure_report(proto, memory=4, window_step=2.0, warn=False)
    assert rep.tau_blk == 30 and rep.n_blocks == 3 and rep.memory == 8 and rep.risk == "high"
    rep2 = block_structure_report({"labels": [0, 0, 1, 1], "times": [0, 4, 8, 12]}, memory=3,
                                  warn=False)
    assert rep2.unit == "s" and rep2.tau_blk == 8 and rep2.memory == 12


def test_reorder_into_blocks_preserves_within_class_order():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 4, 288)
    idx = reorder_into_blocks(y, 12, rng=0)
    assert sorted(idx) == list(range(288))
    ys = y[idx]
    for c in range(4):
        pos = idx[ys == c]
        assert np.all(np.diff(pos) > 0)  # time order kept within class
    d = block_durations(ys)
    assert np.median(d) == 12


def test_cli_check_and_recommend(tmp_path, capsys):
    from eegdrift.cli import main

    y = block_labels(200, 2, 25, rng=0)
    f = tmp_path / "events.csv"
    f.write_text("onset,trial_type\n" + "\n".join(f"{2.0 * i},{'LR'[c]}" for i, c in enumerate(y)))
    assert main(["check", "--labels", str(f), "--memory", "10"]) == 2  # 20 s <= 50 s
    assert "track task state" in capsys.readouterr().out
    assert main(["check", "--labels", str(f), "--memory", "200", "--json"]) == 0
    np.save(tmp_path / "y.npy", y)
    assert main(["recommend", "--labels", str(tmp_path / "y.npy")]) == 0
    assert "112" in capsys.readouterr().out.split("\n")[-2]
