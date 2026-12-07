"""Routing-only normalization: invariance, finite gradients and old checkpoints."""
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from soft_prototypes import SoftPrototypeLoss, PrototypeOptimizer
from checkpoint import save_checkpoint, restore_checkpoint

torch.manual_seed(42)
x = torch.randn(15, 4)
y = torch.linspace(-3, 3, 15)
raw = SoftPrototypeLoss(max_clusters=3)
norm = SoftPrototypeLoss(max_clusters=3, route_norm='l2')
raw.initialize(x, y)
norm.initialize(x, y)
torch.testing.assert_close(raw.centers, norm.centers, atol=0, rtol=0)
torch.testing.assert_close(raw.sentiments, norm.sentiments, atol=0, rtol=0)
q, distance = norm.assignments(x)
probe = x.clone().requires_grad_(True)
semantic = norm.loss_terms(probe, y)[0]['semantic']
feature_grad, center_grad = torch.autograd.grad(semantic, (probe, norm.centers))
assert feature_grad.norm() > 0 and center_grad.norm() > 0
assert torch.isfinite(feature_grad).all() and torch.isfinite(center_grad).all()
# Pure L2 routing gradients are tangent to the sphere (radial derivative zero).
torch.testing.assert_close((feature_grad * probe).sum(-1), torch.zeros(len(x)), atol=1e-7, rtol=0)
expected_scale = torch.nn.functional.normalize(x, dim=-1, eps=1e-6).var(0, unbiased=False).mean()
torch.testing.assert_close(norm.routing_scale, expected_scale)
# Independently rescaling each sample and each center cannot change L2 routing.
with torch.no_grad():
    norm.centers.mul_(torch.tensor([[.1], [2.], [10.]]))
q_scaled, d_scaled = norm.assignments(x * torch.linspace(.1, 10., 15)[:, None])
torch.testing.assert_close(q, q_scaled)
torch.testing.assert_close(distance, d_scaled)
# Geometry continues to see the raw centers, not unit vectors.
assert norm.get_current_clusters_info(torch.device('cpu'))[0] is norm.centers
assert not torch.allclose(norm.centers.norm(dim=-1), torch.ones(3))
edge = torch.zeros(3, 4, requires_grad=True)
loss = norm(edge, torch.tensor([-1., 0., 1.]))
loss.backward()
assert torch.isfinite(loss) and torch.isfinite(edge.grad).all()
assert norm.centers.grad is not None and torch.isfinite(norm.centers.grad).all()
# Compare raw routing to the pre-normalization formula, exactly.
q_raw, d_raw = raw.assignments(x)
old = (x[:, None] - raw.centers[None]).square().mean(-1) / raw.routing_scale
torch.testing.assert_close(d_raw, old, atol=0, rtol=0)
torch.testing.assert_close(q_raw, torch.softmax(-old / raw.temperature, -1), atol=0, rtol=0)
model = torch.nn.Linear(4, 1)
opt = torch.optim.Adam(model.parameters())
metric_opt = PrototypeOptimizer(norm, .001, 0.)
sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt)
with tempfile.TemporaryDirectory() as directory:
    path = Path(directory) / 'state.pt'
    save_checkpoint(path, model, norm, SimpleNamespace(), 1, opt, metric_opt, sched, {}, None, None)
    restored = SoftPrototypeLoss(max_clusters=3)
    restore_checkpoint(path, model, restored, torch.device('cpu'))
    assert restored.route_norm == 'l2'
    torch.testing.assert_close(restored.assignments(x)[0], norm.assignments(x)[0], atol=0, rtol=0)
    # Missing metadata in historical v3 checkpoints means raw routing.
    payload = torch.load(path, weights_only=False)
    del payload['metric_config']['route_norm']
    torch.save(payload, path)
    restore_checkpoint(path, model, restored, torch.device('cpu'))
    assert restored.route_norm == 'none'
print('PASS: shared raw initialization, routing-scale formula, radial invariance, nonzero tangent gradients, raw geometry, zero-vector gradients, raw equivalence and checkpoint compatibility')
