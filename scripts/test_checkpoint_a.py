"""A boundary: no MMC forward/cache/optimizer state, including repeated restore."""
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from checkpoint import save_checkpoint, restore_checkpoint
from PyMMLCNLoss import PyMMLCNLoss
from optimizers import PSDAdam

device = torch.device('cpu')
torch.manual_seed(1111)


def build():
    model = torch.nn.Linear(4, 1)
    model.hp = SimpleNamespace(use_mmc=False, use_geometry=False, gamma=.05, projection='fig2')
    metric = PyMMLCNLoss(max_clusters=2)
    metric._ensure_params(4, device)
    opt = torch.optim.Adam(model.parameters(), lr=.001)
    metopt = PSDAdam(metric.parameters(), lr=.001)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt)
    return model, metric, opt, metopt, scheduler


def step(model, opt, x):
    opt.zero_grad()
    model(x).square().mean().backward()
    opt.step()


x = torch.randn(5, 4)
model, metric, opt, metopt, scheduler = build()
step(model, opt, x)
expected = model(x).detach().clone()
with tempfile.TemporaryDirectory() as directory:
    path = Path(directory) / 'a.pt'
    save_checkpoint(path, model, metric, model.hp, 1, opt, metopt, scheduler,
                    {'rule': 'validation'}, None, None)
    original = torch.load(path, weights_only=False)
    assert '_M_0' not in original['metric']
    assert original['clusters']['centers'].shape == (0, 4)
    assert original['clusters']['count'] == 0 and original['clusters']['bins'] == []
    assert not original['optimizer_metric']['state']
    fresh, fm, fo, fmo, fs = build()
    for repeat in range(2):
        # Saved flags must override the receiving model's defaults.
        fresh.hp.use_geometry = True
        restore_checkpoint(path, fresh, fm, device, fo, fmo, fs, restore_rng=True)
        assert not fresh.hp.use_geometry
        assert fm._cached_K == 0 and fm._cached_centers_bins == []
        assert fm._cached_centers.shape == (0, 4) and fm._M_0 is fm.M_0
        assert not fmo.state
        torch.testing.assert_close(fresh(x), expected, rtol=0, atol=0)
    step(model, opt, x)
    step(fresh, fo, x)
    torch.testing.assert_close(fresh(x), model(x), rtol=0, atol=0)
    roundtrip = Path(directory) / 'roundtrip.pt'
    save_checkpoint(roundtrip, fresh, fm, fresh.hp, 2, fo, fmo, fs,
                    {'rule': 'validation'}, None, None)
    another, am, ao, amo, ass = build()
    restore_checkpoint(roundtrip, another, am, device, ao, amo, ass)
    torch.testing.assert_close(another(x), fresh(x), rtol=0, atol=0)
    assert am._cached_K == 0 and not amo.state
    # Empty centers are valid for A, but never silently valid for full geometry inference.
    original['config']['use_geometry'] = True
    torch.save(original, path)
    try:
        restore_checkpoint(path, another, am, device)
    except ValueError as error:
        assert 'no inference centers' in str(error)
    else:
        raise AssertionError('Geometry-enabled empty cache accepted')
    original['config']['use_geometry'] = False
    original['clusters']['count'] = 1
    torch.save(original, path)
    try:
        restore_checkpoint(path, another, am, device)
    except ValueError as error:
        assert 'Inconsistent cluster cache' in str(error)
    else:
        raise AssertionError('Malformed A cache accepted')
print('PASS: A empty cache, empty metric optimizer, fresh/repeated/roundtrip reload, next step, and invalid cache rejection')
