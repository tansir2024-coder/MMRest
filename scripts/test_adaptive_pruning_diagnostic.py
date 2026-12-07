"""Small independent slot-selection and projection oracles for the diagnostic."""
from types import SimpleNamespace
import numpy as np
import torch
from diagnose_adaptive_pruning import GeometrySlots, route_details, metrics
from diagnose_validation_geometry import summarize

m = SimpleNamespace(centers=torch.tensor([[0., 0.], [10., 0.], [1., 0.]]),
                    M_0=torch.eye(2), Delta_M=torch.stack([torch.eye(2)*i for i in range(3)]),
                    sentiments=torch.tensor([-1., 0., 1.]), beta=0., gate_mode='sigmoid', max_clusters=3,
                    _label_bin=lambda values: np.arange(len(values)))
before = {k: v.clone() for k, v in vars(m).items() if isinstance(v, torch.Tensor)}
noncontiguous = GeometrySlots(m, [0, 2]).get_current_clusters_info('cpu')
torch.testing.assert_close(noncontiguous[0], m.centers[[0, 2]])
torch.testing.assert_close(noncontiguous[2], m.Delta_M[[0, 2]])
x = torch.tensor([[.8, 0.]]).repeat(6, 1)
slots, bias = route_details(x, GeometrySlots(m, [0, 1, 2]), 'fig2')
assert slots.tolist() == [[[2, 0]] * 3] * 2
torch.testing.assert_close(bias, torch.full((2, 1), .2))
slots, bias = route_details(x, GeometrySlots(m, [0, 1]), 'fig2')
assert slots.tolist() == [[[0, 1]] * 3] * 2
torch.testing.assert_close(bias, torch.full((2, 1), .8))
for formula in ('fig2', 'eq20'):
    slots, bias = route_details(x, GeometrySlots(m, [2]), formula)
    assert slots.tolist() == [[[2, 2]] * 3] * 2
    assert torch.count_nonzero(bias) == 0
for key, value in before.items():
    torch.testing.assert_close(getattr(m, key), value, atol=0, rtol=0)
for invalid in ([], [0, 0], [-1], [3]):
    try:
        GeometrySlots(m, invalid)
    except ValueError:
        pass
    else:
        raise AssertionError('Invalid view accepted')
assert metrics([1, -1], [1, 0]) == {'mae': .5, 'acc5': .5, 'acc7': .5}
r = summarize([1, 1, 1], [0, 1, 1], [1, 0, 1])
assert r['absolute_error_reduced'] == r['absolute_error_increased'] == r['absolute_error_unchanged'] == 1
assert r['acc7']['corrected'] == r['acc7']['new_errors'] == 1
print('PASS: slot identity, analytical top-two/projection, one-slot boundary, immutable view and paired metrics')
