"""Behavioral oracles for gate gradients, actual pruning and exact resume."""
import argparse
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from soft_prototypes import SoftPrototypeLoss, PrototypeOptimizer, metric_from_config
from checkpoint import save_checkpoint, restore_checkpoint
from model import MMRest

torch.manual_seed(42)
x = torch.randn(15, 3, requires_grad=True)
y = torch.linspace(-3, 3, len(x))


def make(k=3, **kwargs):
    m = SoftPrototypeLoss(max_clusters=k, **kwargs)
    m.initialize(x.detach(), y)
    return m


m = make(gate_mode='sigmoid')
fixed = make()
torch.testing.assert_close(m(x, y), fixed(x, y), atol=0, rtol=0)
torch.testing.assert_close(m.assignments(x)[0], fixed.assignments(x)[0], atol=0, rtol=0)
opt = PrototypeOptimizer(m, .001, 0.)
m(x, y).backward()
opt.step()
assert not opt.gate.state, 'Gate optimizer must not advance during warmup'

m.gate_strength.fill_(1.)
for mode in ('soft', 'detached_soft'):
    m.assignment_mode = mode
    semantic = m.loss_terms(x, y)[0]['semantic']
    gx, gg = torch.autograd.grad(semantic, (x, m.gate_logits), allow_unused=True)
    assert gg.norm() > 0
    assert gx is None if mode == 'detached_soft' else gx.norm() > 0
md = make(gate_mode='sigmoid').double()
md.gate_strength.fill_(1.)
xd, yd = x.detach().double(), y.double()
analytic = torch.autograd.grad(md.loss_terms(xd, yd)[0]['semantic'], md.gate_logits)[0][0]
value, eps = md.gate_logits[0].item(), 1e-5
with torch.no_grad():
    md.gate_logits[0] = value + eps
plus = md.loss_terms(xd, yd)[0]['semantic']
with torch.no_grad():
    md.gate_logits[0] = value - eps
minus = md.loss_terms(xd, yd)[0]['semantic']
torch.testing.assert_close(analytic, (plus - minus) / (2 * eps), atol=1e-7, rtol=1e-4)

# Non-contiguous selection must pair centers with their own metric slots.
with torch.no_grad():
    m.gate_logits.copy_(torch.tensor([-4., 4.]))
    m.Delta_M[2].copy_(torch.eye(3) * .2)
m.eval()
centers, _, matrices, k, bins, _ = m.get_current_clusters_info('cpu')
assert k == 2 and m.gate_diagnostics()['active_indices'] == [0, 2]
torch.testing.assert_close(centers, m.centers[[0, 2]])
torch.testing.assert_close(matrices, m.Delta_M[[0, 2]])
q, _ = m.assignments(x)
assert torch.count_nonzero(q[:, 1]) == 0
torch.testing.assert_close(q.sum(1), torch.ones(len(x)))

# Independent compact model: removed slots cannot be positives OR negatives.
compact = make(k=2, assignment_mode='detached_soft')
with torch.no_grad():
    compact.M_0.copy_(m.M_0)
    compact.Delta_M.copy_(m.Delta_M[[0, 2]])
    compact.centers.copy_(m.centers[[0, 2]])
    compact.sentiment_logits.copy_(m.sentiment_logits[[0, 2]])
    compact.routing_scale.copy_(m.routing_scale)
compact.eval()
for name, term in compact.loss_terms(x, y)[0].items():
    torch.testing.assert_close(term, m.loss_terms(x, y)[0][name])

# Exercise the production forward/geometry code with small encoder fixtures.
class Text(torch.nn.Module):
    def forward(self, sentences, *args):
        return sentences[:, None, :]


class Modality(torch.nn.Module):
    def forward(self, features, lengths):
        return features, None


class Fusion(torch.nn.Module):
    def forward(self, features):
        return features, features.mean(-1, keepdim=True)


model = MMRest.__new__(MMRest)
torch.nn.Module.__init__(model)
model.hp = SimpleNamespace(use_geometry=True, gamma=.05, projection='fig2')
model.text_enc, model.visual_enc, model.acoustic_enc = Text(), Modality(), Modality()
for name in ('clus_text', 'getresNet', 'getresNet2', 'getresNet3', 'getresNet4', 'conv_res'):
    setattr(model, name, torch.nn.Identity())
model.fusion_prj = Fusion()


def predict(metric):
    return model(x, x * .7, x * 1.2, None, None, None, None, None, c_sim_loss=metric)[0]


before = {key: value.clone() for key, value in m.state_dict().items()}
for formula in ('fig2', 'eq20'):
    model.hp.projection = formula
    torch.testing.assert_close(predict(m), predict(compact), atol=0, rtol=0)
for name, value in m.state_dict().items():
    torch.testing.assert_close(value, before[name], atol=0, rtol=0)
with torch.no_grad():
    m.gate_logits.fill_(-8.)
for formula in ('fig2', 'eq20'):
    model.hp.projection = formula
    torch.testing.assert_close(predict(m), predict(None), atol=0, rtol=0)
assert m.active_mask().sum() == 1
assert m.loss_terms(x, y)[0]['inter'] == 0

# Capacity alone closes optional gates, never the anchor.
capacity = make(gate_mode='sigmoid')
capacity.gate_strength.fill_(1.)
gate_opt = torch.optim.Adam([capacity.gate_logits], lr=.05)
start = capacity.gate_diagnostics()['soft_capacity']
for _ in range(100):
    gate_opt.zero_grad()
    capacity.weighted_terms(x, y)[0]['capacity'].backward()
    gate_opt.step()
assert capacity.active_mask().tolist() == [True, False, False]
assert capacity.gate_diagnostics()['soft_capacity'] < start
single = make(k=1, gate_mode='sigmoid')
single.gate_strength.fill_(1.)
assert torch.isfinite(single(x, y)) and single.active_mask().sum() == 1

# Save gate state, active slot identities and Adam moments; match next update.
m.train()
main_model = torch.nn.Linear(3, 1)
main = torch.optim.Adam(main_model.parameters(), lr=.001)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(main)


def step(mod, metric, main_opt, metric_opt):
    main_opt.zero_grad()
    metric_opt.zero_grad()
    (mod(x.detach()).square().mean() + metric(x.detach(), y)).backward()
    main_opt.step()
    metric_opt.step()
    metric.sync_cache()


step(main_model, m, main, opt)
with tempfile.TemporaryDirectory() as directory:
    path = Path(directory) / 'gated.pt'
    save_checkpoint(path, main_model, m, argparse.Namespace(), 4, main, opt, scheduler, {}, None, None)
    payload = torch.load(path, weights_only=False)
    assert payload['format_version'] == 4
    fresh = metric_from_config(payload['metric_config'], payload['metric_type'])
    fresh._ensure_params(3, 'cpu')
    fresh_model = torch.nn.Linear(3, 1)
    fresh_main = torch.optim.Adam(fresh_model.parameters(), lr=.001)
    fresh_opt = PrototypeOptimizer(fresh, .001, 0.)
    fresh_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(fresh_main)
    restore_checkpoint(path, fresh_model, fresh, 'cpu', fresh_main, fresh_opt, fresh_scheduler)
    assert fresh.gate_diagnostics() == m.gate_diagnostics()
    step(main_model, m, main, opt)
    step(fresh_model, fresh, fresh_main, fresh_opt)
    for name, value in m.state_dict().items():
        torch.testing.assert_close(value, fresh.state_dict()[name], atol=0, rtol=0)
    torch.testing.assert_close(main_model(x), fresh_model(x), atol=0, rtol=0)
    try:
        restore_checkpoint(path, fresh_model, make(), 'cpu')
    except ValueError as error:
        assert 'gate mode mismatch' in str(error)
    else:
        raise AssertionError('Accepted gate mismatch')
    # A validation-best snapshot can precede gate activation.
    pre_gate = make(gate_mode='sigmoid')
    pre_opt = PrototypeOptimizer(pre_gate, .001, 0.)
    save_checkpoint(path, main_model, pre_gate, argparse.Namespace(), 2, main, pre_opt, scheduler, {}, None, None)
    pre_fresh = make(gate_mode='sigmoid')
    pre_fresh_opt = PrototypeOptimizer(pre_fresh, .001, 0.)
    restore_checkpoint(path, fresh_model, pre_fresh, 'cpu', optimizer_metric=pre_fresh_opt)
    assert float(pre_fresh.gate_strength) == 0 and not pre_fresh_opt.gate.state
    torch.testing.assert_close(pre_fresh.assignments(x)[0], pre_gate.assignments(x)[0], atol=0, rtol=0)
try:
    make(gate_mode='sigmoid', assignment_mode='hard')
except ValueError:
    pass
else:
    raise AssertionError('Accepted hard gated routing')

report = {'status': 'passed', 'checks': [
    'exact fixed-k equivalence before gate activation', 'gate optimizer frozen during warmup',
    'detached distance routing preserves gate gradients', 'gate finite difference',
    'non-contiguous center and Delta_M selection', 'removed positives and negatives match compact model',
    'production geometry matches compact model with fig2 and eq20', 'K=1 geometry equals base prediction',
    'capacity-only optimization prunes with protected anchor', 'K=1 finite loss',
    'inference does not mutate state', 'v4 checkpoint and next-update equality',
    'pre-activation checkpoint with empty gate Adam state', 'gate mismatch rejection']}
(ROOT / 'reports/adaptive-prototype-unit-checks.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
print('PASS: ' + ', '.join(report['checks']))
