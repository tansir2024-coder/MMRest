"""Behavioral checks for soft routing, gradient flow, state and optimizer resume."""
import argparse
import json
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from soft_prototypes import SoftPrototypeLoss, PrototypeOptimizer, metric_from_config
from checkpoint import save_checkpoint, restore_checkpoint
from PyMMLCNLoss import PyMMLCNLoss
from config import get_args


def make(k=3):
    metric = SoftPrototypeLoss(max_clusters=k, v1=.8, xi=3.)
    metric._ensure_params(3, torch.device('cpu'))
    metric.initialize(x.detach(), y)
    return metric


torch.manual_seed(42)
x = torch.randn(12, 3, requires_grad=True)
y = torch.tensor([-2., -1., 0., 1., 2., 3., -2., -1., 0., 1., 2., 3.])
m = make()
q, _ = m.assignments(x)
torch.testing.assert_close(q.sum(1), torch.ones(len(x)))
assert bool((q > 0).all())
before = m.centers.detach().clone()
with patch.object(m, '_kmeans_cpu', side_effect=AssertionError('unexpected reclustering')):
    loss = m(x, y)
    loss.backward()
for param in (x, m.centers, m.sentiment_logits, m.M_0, m.Delta_M):
    assert param.grad is not None and torch.isfinite(param.grad).all() and param.grad.norm() > 0
torch.testing.assert_close(before, m.centers, atol=0, rtol=0)
report = {'loss': float(loss), 'diagnostics': m.last_diagnostics,
          'eta_scaled_gradient_norms': m.gradient_diagnostics(x, y, .01)}

# Verify a routing gradient numerically; no argmax/detach may intercept it.
md = make().double()
xd = x.detach().double().requires_grad_(True)
semantic = md.loss_terms(xd, y.double())[0]['semantic']
grad = torch.autograd.grad(semantic, md.centers)[0][0, 0]
eps = 1e-5
original = md.centers[0, 0].item()
with torch.no_grad():
    md.centers[0, 0] = original + eps
plus = md.loss_terms(xd, y.double())[0]['semantic']
with torch.no_grad():
    md.centers[0, 0] = original - eps
minus = md.loss_terms(xd, y.double())[0]['semantic']
torch.testing.assert_close(grad, (plus - minus) / (2 * eps), atol=1e-6, rtol=1e-4)

# Jointly permuting prototype slots and their metrics leaves the objective invariant.
permuted = make()
permuted.load_state_dict(m.state_dict())
perm = torch.tensor([2, 0, 1])
with torch.no_grad():
    for p in (permuted.centers, permuted.sentiment_logits, permuted.Delta_M):
        p.copy_(p[perm].clone())
torch.testing.assert_close(permuted(x, y), m(x, y))

# K=1, a singleton, and all labels in one bin must remain finite and differentiable.
for k in (1, 3):
    edge = make(k)
    for features, labels in [(x[:1], y[:1]), (x, torch.zeros_like(y))]:
        value = edge(features, labels)
        assert torch.isfinite(value)
        value.backward()
    full = edge.loss_terms(x, y)[0]['regularizer']
    tail = edge.loss_terms(x[:1], y[:1])[0]['regularizer']
    torch.testing.assert_close(full, tail, atol=0, rtol=0)

# Normalized pair terms match explicit weighted enumeration.
terms, q = m.loss_terms(x, y)
bins = m._label_bin(y.numpy())
total, mass_total = x.new_zeros(()), x.new_zeros(())
for j in range(3):
    mat = m.M_0 + m.Delta_M[j] + m.beta * torch.eye(3)
    sn, dn, sm, dm = [x.new_zeros(()) for _ in range(4)]
    for a in range(len(x)):
        for b in range(a + 1, len(x)):
            weight = q[a, j] * q[b, j]
            diff = x[a] - x[b]
            distance = diff @ mat @ diff
            if bins[a] == bins[b]:
                sn, sm = sn + weight * distance, sm + weight
            else:
                dn, dm = dn + weight * distance, dm + weight
    total = total + (sm + dm) * torch.relu(sn / sm - dn / dm + m.xi)
    mass_total = mass_total + sm + dm
torch.testing.assert_close(terms['intra'], total / mass_total)

# Square centers (K=D here) must use ordinary Adam, never PSD projection.
opt = PrototypeOptimizer(m, lr=.001, weight_decay=0.)
assert opt.prototype.param_groups[0]['params'][0] is m.centers
assert all(p is not m.centers for p in opt.matrix.param_groups[0]['params'])
model = torch.nn.Linear(3, 1)
main = torch.optim.Adam(model.parameters(), lr=.001)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(main)


def step(model, metric, main, opt):
    main.zero_grad()
    opt.zero_grad()
    objective = model(x.detach()).square().mean() + metric(x.detach(), y)
    objective.backward()
    main.step()
    opt.step()
    metric.sync_cache()


step(model, m, main, opt)
assert not torch.equal(before, m.centers)
assert float(torch.linalg.eigvalsh(m.M_0).min()) >= -1e-6
state_before = {key: value.clone() for key, value in m.state_dict().items()}
m.eval()
with torch.no_grad():
    live, _, _, count, _, _ = m.get_current_clusters_info(torch.device('cpu'))
    q_before, _ = m.assignments(x)
assert live is m.centers and count == 3
for key, value in m.state_dict().items():
    torch.testing.assert_close(value, state_before[key], atol=0, rtol=0)

with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / 'checkpoint.pt'
    save_checkpoint(path, model, m, argparse.Namespace(cluster_mode='soft_prototypes'), 2,
                    main, opt, scheduler, {'rule': 'validation'}, None, None)
    payload = torch.load(path, weights_only=False)
    assert payload['format_version'] == 3
    fresh = metric_from_config(payload['metric_config'], payload['metric_type'])
    fresh._ensure_params(3, torch.device('cpu'))
    fresh_model = torch.nn.Linear(3, 1)
    fresh_main = torch.optim.Adam(fresh_model.parameters(), lr=.001)
    fresh_opt = PrototypeOptimizer(fresh, .001, 0.)
    fresh_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(fresh_main)
    restore_checkpoint(path, fresh_model, fresh, torch.device('cpu'), fresh_main, fresh_opt, fresh_scheduler)
    torch.testing.assert_close(fresh.assignments(x)[0], q_before, atol=0, rtol=0)
    torch.testing.assert_close(fresh(x, y), m(x, y), atol=0, rtol=0)
    # Resume must reproduce the next update, not only the loaded predictions.
    step(model, m, main, opt)
    step(fresh_model, fresh, fresh_main, fresh_opt)
    for name, parameter in m.named_parameters():
        if name != '_M_0':
            torch.testing.assert_close(parameter, dict(fresh.named_parameters())[name], atol=0, rtol=0)
    torch.testing.assert_close(model(x), fresh_model(x), atol=0, rtol=0)
    restore_checkpoint(path, fresh_model, fresh, torch.device('cpu'))
    restore_checkpoint(path, fresh_model, fresh, torch.device('cpu'))
    try:
        restore_checkpoint(path, fresh_model, PyMMLCNLoss(), torch.device('cpu'))
    except ValueError as error:
        assert 'type mismatch' in str(error)
    else:
        raise AssertionError('Accepted incompatible metric class')

with patch.object(sys, 'argv', ['test', '--cluster_mode', 'soft_prototypes']):
    config = get_args()
assert config.k == 7 and config.prototype_warmup_epochs == 1
report['status'] = 'passed'
report['checks'] = ['soft gradients and finite difference', 'slot permutation invariance',
                    'singleton/K=1/no-negative-pair boundaries', 'explicit pair enumeration',
                    'live inference without state mutation', 'optimizer separation',
                    'checkpoint and next-step resume equivalence', 'mismatched type rejection']
out = ROOT / 'reports/soft-prototype-unit-checks.json'
out.write_text(json.dumps(report, indent=2), encoding='utf-8')
print('PASS: ' + ', '.join(report['checks']))
