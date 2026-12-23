"""A one-dimensional residual network. Time is the last dimension in PyTorch."""

from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import fuse_conv_bn_eval

WIDTHS = {"XS": (8, 16), "S": (16, 24), "M": (24, 32), "L": (32, 48)}
LAYERS = ("dw1", "pw1", "dw2", "pw2", "rdw", "rpw", "fc1", "out")


def conv(cin, cout, kernel=1, groups=1, stride=1, padding=0):
    layer = nn.Conv1d(cin, cout, kernel, stride, padding, groups=groups, bias=False)
    nn.init.kaiming_normal_(layer.weight)
    return nn.Sequential(layer, nn.BatchNorm1d(cout))


class ActivityNet(nn.Module):
    def __init__(self, width, dropout=0.1):
        super().__init__()
        a, b = WIDTHS[width]
        self.width = width
        self.dw1 = conv(6, 6, 5, 6, padding=2)
        self.pw1 = conv(6, a)
        self.dw2 = conv(a, a, 5, a, stride=2)
        self.pw2 = conv(a, b)
        self.rdw = conv(b, b, 3, b, padding=1)
        self.rpw = conv(b, b)
        self.fc1 = nn.Linear(b, 32)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(32, 6)
        nn.init.kaiming_normal_(self.fc1.weight)
        nn.init.xavier_uniform_(self.out.weight)
        nn.init.zeros_(self.fc1.bias)
        nn.init.zeros_(self.out.bias)

    def forward(self, x, *, features=False):
        if x.ndim != 3 or x.shape[1:] != (6, 128):
            raise ValueError("Expected [batch, 6 axes, 128 samples]")
        x = F.relu6(self.dw1(x))
        x = F.relu6(self.pw1(x))
        # The 64 output positions start at -1, 1, 3, ... , 125.
        x = F.relu6(self.dw2(F.pad(x, (1, 2))))
        skip = F.relu6(self.pw2(x))
        x = F.relu6(self.rdw(skip))
        residual = F.relu6(self.rpw(x) + skip)
        hidden = F.relu6(self.fc1(residual.mean(-1)))
        if features:
            return {"pw2": skip, "rpw": residual, "fc1": hidden}
        return self.out(self.drop(hidden))

    def folded(self):
        result = deepcopy(self).eval()
        for name in LAYERS[:6]:
            setattr(result, name, fuse_conv_bn_eval(*getattr(result, name)))
        return result


def inputs(time_major):
    return torch.from_numpy(time_major).transpose(1, 2).contiguous()
