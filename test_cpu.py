import shutil
from pathlib import Path

import pytest
import torch

from indra_bit_engine import TieredLinear
from cpu_kernel import packed_cpu


@pytest.mark.parametrize("fraction", [0, 0.3, 1])
@pytest.mark.parametrize("method", ["minmax", "calibrated-symmetric"])
@pytest.mark.parametrize("group", [8, 32])
def test_kernel(fraction, method, group):
    if not Path('/proc/cpuinfo').exists() or not shutil.which("g++"):
        pytest.skip("Linux and g++ required")
    from cpu_kernel import load_cpu
    try:
        load_cpu()
    except RuntimeError:
        pytest.skip("CPU lacks required instructions")
    torch.manual_seed(26)
    weight = torch.randn(13, 96)
    weight[0].fill_(-0.5)
    layer = TieredLinear(weight, fraction, group, torch.randn(13),
                         calibration=torch.randn(16, 96), quantizer=method)
    for x in (torch.randn(192)[::2], torch.randn(1, 1, 96), torch.randn(3, 96)):
        layer.cpu_fused = False
        expected = layer(x)
        layer.cpu_fused = True
        torch.testing.assert_close(layer(x), expected, atol=2e-5, rtol=2e-5)


def test_layout_guard():
    layer = TieredLinear(torch.randn(4, 64), 0, 32)
    layer.scales = layer.scales[:, :1]
    with pytest.raises(ValueError, match="layout"):
        packed_cpu(layer, torch.ones(1, 64))


def test_wrong_width():
    with pytest.raises(ValueError, match="width"):
        TieredLinear(torch.randn(4, 64), 0, 32)(torch.ones(2, 32))
