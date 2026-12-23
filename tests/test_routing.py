import numpy as np
import pytest

from armhar import routing as rt
from armhar.experiment import Search, burst


def test_banks_and_inclusive_limits():
    groups = list(rt.banks())
    assert len(set(groups)) == 174
    for count, n in enumerate((12, 54, 108), 1):
        assert len([b for b in groups if len(b) == count]) == n
    assert rt.action(6, 223) == -1
    assert rt.action(6, 224) == 27
    assert rt.action(6, 319) == 27
    assert rt.action(6, 320) == 26
    with pytest.raises(ValueError):
        rt.table((0, 0), {}, 0, [100] * 12)


def test_entropy():
    x = np.zeros((2, 128, 6), dtype=np.int8)
    x[1] = np.tile(np.arange(-120, 128, 16), 8)[:, None]
    assert rt.entropy(x).tolist() == [0, 4096]
    assert rt.cutoffs(x[:1]) == [0]


def test_table_and_direct_agree():
    q = np.arange(12) / 12
    stats = {"global": q, "local": np.stack([q, q[::-1], np.ones(12)])}
    sizes = np.arange(12) * 256 + 1600
    for group in [(0,), (0, 6), (0, 4, 11)]:
        policy = rt.table(group, stats, 0.04, sizes)
        for g in range(520):
            for k in range(3):
                p = stats["local"][k] if len(group) > 1 else q
                expected = rt.choose(group, g, p, 0.04, sizes)
                assert rt.lookup(policy, g, k) == expected
    assert rt.choose((0, 6), 512, np.ones(12), 0, sizes) == 2


def test_subject_out_of_fold_and_budgets():
    y = np.tile(np.arange(6), 8)
    pid = np.repeat([1, 2, 3, 4], 12)
    rng = np.random.default_rng(17)
    predictions = rng.integers(0, 6, (12, len(y)))
    predictions[0, :] = y
    predictions[6, :12] = y[:12]
    arrays = {
        "y": y,
        "subject": pid,
        "pred": predictions,
        "bin": y % 3,
        "fit_counts": np.full(6, 8),
        "grants": np.stack([burst(pid, 501), np.full(len(y), 256)]),
    }
    meta = {"cuts": [100, 200], "profiles": [{"bytes": 2000}] * 12}
    search = Search(meta, arrays)
    assert search.folds[0]["global"][6] == pytest.approx((predictions[6, 12:] == y[12:]).mean())
    best = search.search()
    assert best["oof"]["macro_f1"] == 1
    assert best["names"] == ["XS-I8"] and best["bank_bytes"] == 2080
    assert not search.search("fixed", "two_buffer")["eligible"]
    assert not search.search(cap=2000)["eligible"]
    assert search.search("fixed")["oof"]["missed"] == 0


def test_empty_bin_and_constant_grant():
    y = np.array([1, 1, 2])
    q = rt.quality(y, y[None, :], np.zeros_like(y), np.ones(6), 2)
    assert q["local"][1, 0] == q["global"][0] == 1
    s = np.repeat([27, 28, 29, 30], 45)
    np.testing.assert_array_equal(burst(s, 501), burst(s, 501))
