"""Checks for the formula world-model baseline: python -m pytest tests/test_formula_wm.py (or python tests/test_formula_wm.py).

1. the program reproduces the reference numbers stored with it (fixed synthetic input, CPU, float32);
2. the adapter takes clips exactly as WellDatasetForJEPA returns them for each benchmark system and returns one row of 1102 numbers per clip;
3. a clip's numbers do not depend on the other clips in the batch.
"""
import os, sys
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from physics_jepa.baselines.formula_wm.program import BestStrategy
from physics_jepa.baselines.formula_wm import FormulaWMEncoder

REF = os.path.join(os.path.dirname(os.path.abspath(__file__)), "formula_wm_reference.pt")
CHANS = {"active_matter": 11, "shear_flow": 4, "rayleigh_benard": 4}


def synthetic(seed=0, n=2):
    g = torch.Generator().manual_seed(seed); x = torch.zeros(n, 8, 12, 128, 128)
    k = torch.arange(128) * 2 * torch.pi / 128
    for c in range(8):                                    # smooth periodic fields with a slow drift in time, so every family is exercised
        a = torch.randn(n, 1, 1, 1, generator=g); b = torch.randn(n, 1, 1, 1, generator=g)
        t = torch.arange(8).view(1, 8, 1, 1) * 0.1
        x[:, :, c] = torch.sin(k.view(1, 1, 128, 1) * (1 + c % 3) + a + t) * torch.cos(k.view(1, 1, 1, 128) * (1 + c % 2) + b - t) + 0.1 * torch.randn(n, 8, 128, 128, generator=g)
    return dict(x=x, dx=torch.full((n,), 10 / 128), dy=torch.full((n,), 10 / 128), dt=torch.full((n,), 0.5))


def test_reference():
    torch.manual_seed(0); z = torch.cat([f.reshape(2, -1) for f in BestStrategy()(synthetic())], 1)
    ref = torch.load(REF)
    assert z.shape == ref.shape == (2, 1102)
    ok = torch.isfinite(ref); assert torch.equal(ok, torch.isfinite(z))
    err = ((z - ref).abs() / (ref.abs() + 1e-3))[ok]
    assert float(err.max()) < 1e-3, f"max relative difference {float(err.max()):.2e}"


def test_adapter_and_batch_independence():
    for name, C in CHANS.items():
        enc = FormulaWMEncoder(name); g = torch.Generator().manual_seed(1)
        ctx = torch.randn(3, C, 16, 224, 224, generator=g)
        z = enc(ctx); assert z.shape == (3, 1102) and torch.isfinite(z).all(), name
        z1 = enc(ctx[1:2]); rel = (z[1] - z1[0]).abs() / (z[1].abs() + z.std(0) + 1e-2)     # floating-point level only
        assert float(rel.max()) < 1e-2, (name, float(rel.max()))


if __name__ == "__main__":
    test_reference(); test_adapter_and_batch_independence(); print("formula world model: all checks passed")
