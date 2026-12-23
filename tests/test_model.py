import numpy as np
import pytest
import torch

from armhar.data import Windows
from armhar.metrics import confusion, macro_f1, scores
from armhar.model import WIDTHS, ActivityNet, inputs
from armhar.training import check_fold, optimizer, setup, step


@pytest.mark.parametrize(("width", "count"), [("XS", 1254), ("S", 2198), ("M", 3398), ("L", 6094)])
def test_shapes_folding_and_parameter_counts(width, count):
    setup(17)
    net = ActivityNet(width)
    x = np.random.default_rng(1).standard_normal((8, 128, 6), dtype=np.float32)
    fit = Windows(x, np.arange(8) % 6, np.zeros(8), np.arange(8))
    batch = inputs(fit.x)
    assert batch.shape == (8, 6, 128) and batch.is_contiguous()
    assert net(batch).shape == (8, 6)
    assert net(batch, features=True)["rpw"].shape == (8, WIDTHS[width][1], 64)
    assert sum(p.numel() for p in net.parameters() if p.ndim > 1) == count
    loss, norm = step(net, optimizer(net, 0.001), batch, torch.from_numpy(fit.y))
    assert 0 < loss < 100 and norm > 0
    assert check_fold(net, fit) < 1e-4
    with pytest.raises(ValueError):
        net(torch.from_numpy(fit.x))


def test_subject_scores_rejections_and_missing_classes():
    y = np.array([1, 1, 1, 0, 0])
    pred = np.array([1, 1, 1, -1, 0])
    person = np.array([7, 7, 7, 9, 9])
    report = scores(y, pred, person)
    assert report["accuracy"] == 0.8
    assert report["macro_f1"] == pytest.approx((1 + 2 / 3) / 2)
    assert report["missed"] == 1
    assert macro_f1(confusion(y, np.full(len(y), -1))) == 0
    with pytest.raises(ValueError):
        confusion(y, pred + 6)
