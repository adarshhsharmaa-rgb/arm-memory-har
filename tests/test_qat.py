import numpy as np
import pytest
import torch

from armhar import integer
from armhar.model import ActivityNet, inputs
from armhar.qat import Simulated, quantized


def test_rounding_and_gradient():
    v = torch.tensor([-3.0, -0.5, 0.0, 0.5, 3.0], requires_grad=True)
    q = quantized(v, -2, 2)
    assert q.tolist() == [-2, -1, 0, 1, 2]
    q.sum().backward()
    assert v.grad.tolist() == [0, 1, 1, 1, 0]


@pytest.mark.parametrize("mask", integer.MASKS.values())
def test_frozen_scales_and_finite_gradients(mask):
    torch.manual_seed(19)
    net = ActivityNet("XS").eval().folded()
    bits = dict(zip(integer.ELIGIBLE, mask, strict=True))
    sw = integer.scales(net, bits)
    fake = Simulated(net, bits, sw).eval()
    q = np.random.default_rng(908).integers(-127, 128, size=(3, 128, 6), dtype=np.int8)
    real = integer.forward(integer.quantize(net, bits, sw), q)["out"]
    out = fake(inputs(q.astype(np.float32) * integer.SCALE))
    # On this fixture there are no FP32 ties near a fixed-point threshold.
    np.testing.assert_array_equal((out * 256).detach().numpy(), real)
    out.square().sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in fake.parameters())
