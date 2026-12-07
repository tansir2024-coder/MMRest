"""Control semantics, training-only split access, and population-statistic oracles."""
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from soft_prototypes import SoftPrototypeLoss
from prototype_diagnostics import summarize_memberships
from create_dataset import MOSI
from checkpoint import save_checkpoint, restore_checkpoint
from soft_prototypes import PrototypeOptimizer

torch.manual_seed(9)
x = torch.randn(12, 3, requires_grad=True)
y = torch.linspace(-3, 3, 12)
m = SoftPrototypeLoss(max_clusters=3)
m.initialize(x.detach(), y)
repeat = SoftPrototypeLoss(max_clusters=3)
repeat.initialize(x.detach(), y)
torch.testing.assert_close(m.centers, repeat.centers, atol=0, rtol=0)
q, d = m.assignments(x)
soft_terms = m.loss_terms(x, y)[0]
m.assignment_mode = 'detached_soft'
qd, _ = m.assignments(x)
torch.testing.assert_close(q, qd, atol=0, rtol=0)
assert q.requires_grad and not qd.requires_grad
detached_terms = m.loss_terms(x, y)[0]
for key in soft_terms:
    torch.testing.assert_close(soft_terms[key], detached_terms[key], atol=0, rtol=0)
assert torch.autograd.grad(soft_terms['semantic'], x, retain_graph=True)[0].norm() > 0
assert torch.autograd.grad(detached_terms['semantic'], x, allow_unused=True)[0] is None
m.assignment_mode = 'hard'
qh, _ = m.assignments(x)
assert not qh.requires_grad
torch.testing.assert_close(qh.sum(1), torch.ones(12))
assert set(qh.flatten().tolist()) <= {0., 1.}
assert torch.equal(qh.argmax(1), d.argmin(1))
m(x, y).backward()
assert m.centers.grad is not None and m.centers.grad.norm() > 0
assert m.sentiment_logits.grad is not None and m.sentiment_logits.grad.norm() > 0

# Cached train and valid loads must never open test.pkl or the all-split raw file.
for mode, expected in [('train', 'train.pkl'), ('valid', 'dev.pkl')]:
    calls = []
    def guarded(path):
        calls.append(Path(path).name)
        assert Path(path).name == expected
        return ['fixture']
    with patch('create_dataset.load_pickle', side_effect=guarded):
        dataset = MOSI(SimpleNamespace(sdk_dir='.', dataset_dir='fixture', skip_test=True, mode=mode))
        assert dataset.get_data(mode)[0] == ['fixture']
    assert calls == [expected]
with patch('create_dataset.load_pickle', side_effect=FileNotFoundError('missing isolated cache')) as reader:
    try:
        MOSI(SimpleNamespace(sdk_dir='.', dataset_dir='fixture', skip_test=True, mode='train'))
    except FileNotFoundError:
        pass
    else:
        raise AssertionError('Missing cache must fail, not fall back to all-split data')
    assert reader.call_count == 1

modalities = np.repeat(np.arange(3), 4)
centers = np.eye(3)
stats = summarize_memberships(np.eye(3)[modalities], y.numpy(), modalities, centers, 1., np.zeros(3))
assert abs(stats['modality_mutual_information_nats'] - np.log(3)) < 1e-9
assert stats['modality_predictability'] == 1.
uniform = summarize_memberships(np.ones((12, 3)) / 3, y.numpy(), modalities, centers, 1., np.zeros(3))
assert abs(uniform['modality_mutual_information_nats']) < 1e-9
assert abs(uniform['modality_predictability'] - 1/3) < 1e-9

model = torch.nn.Linear(3, 1)
main = torch.optim.Adam(model.parameters())
opt = PrototypeOptimizer(m, .001, 0.)
sched = torch.optim.lr_scheduler.ReduceLROnPlateau(main)
with tempfile.TemporaryDirectory() as directory:
    path = Path(directory) / 'hard.pt'
    save_checkpoint(path, model, m, SimpleNamespace(), 1, main, opt, sched, {}, None, None)
    fresh = SoftPrototypeLoss(max_clusters=3)
    restore_checkpoint(path, model, fresh, torch.device('cpu'))
    assert fresh.assignment_mode == 'hard'
    torch.testing.assert_close(fresh.assignments(x)[0], qh, atol=0, rtol=0)
print('PASS: hard/detached routing, same forward objectives, center learning, isolated split loading, population oracles and checkpoint routing')
