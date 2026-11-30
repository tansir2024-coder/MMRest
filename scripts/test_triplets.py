"""Check full loss/gradients against a scalar oracle and untouched official code."""
import importlib.util
import itertools
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from PyMMLCNLoss import PyMMLCNLoss

spec = importlib.util.spec_from_file_location('official_metric', ROOT / 'official/MMRest/src/PyMMLCNLoss.py')
official = importlib.util.module_from_spec(spec)
spec.loader.exec_module(official)


def fixture(cls, rule, centers, assignments):
    kw = dict(v1=0.8, v2=1.0, xi=3.0, alpha_=1.0, max_clusters=len(centers))
    if cls is PyMMLCNLoss:
        kw['triplet_rule'] = rule
    metric = cls(**kw)
    metric._kmeans_cpu = lambda *a, **k: (np.array(assignments), np.array(centers, dtype=np.float32)[:, None])
    return metric


def oracle(x, bins, centers, assignments, m0, delta):
    # Explicit scalar enumeration: independent of the implementation's masks.
    votes = []
    intra = x.new_zeros(())
    for i in range(len(centers)):
        members = [n for n, group in enumerate(assignments) if group == i]
        counts = {b: sum(bins[n] == b for n in members) for b in sorted(set(bins))}
        votes.append(max(counts, key=counts.get))
        signed_distances = x.new_zeros(())
        pairs = list(itertools.combinations(members, 2))
        for p, q in pairs:
            distance = (x[p, 0] - x[q, 0]).square() * (m0[0, 0] + delta[i, 0, 0] + 0.01)
            signed_distances = signed_distances + (distance if bins[p] == bins[q] else -distance)
        if pairs:
            intra = intra + torch.relu(signed_distances + 3.0)
    inter = x.new_zeros(())
    for n, i, j in itertools.product(range(len(x)), range(len(centers)), range(len(centers))):
        if i != j and bins[n] == votes[i] and bins[n] != votes[j]:
            positive = (x[n, 0] - centers[i]).square() * (m0[0, 0] + delta[i, 0, 0] + 0.01)
            negative = (x[n, 0] - centers[j]).square() * (m0[0, 0] + delta[j, 0, 0] + 0.01)
            inter = inter + torch.relu(positive - negative + (centers[i] - centers[j]) ** 2)
    return (intra + 0.8 * inter + m0.square().sum()) / len(x)


cases = [
    ('same-label centers', [-1, 1, 9, 11, 19, 21], [1, 1, 1, 1, -1, -1], [0, 10, 20], [0, 0, 1, 1, 2, 2]),
    ('minority and tie vote', [-1, 1, 9, 11, 19, 21], [-1, 1, 1, 1, -1, -1], [0, 10, 20], [0, 0, 1, 1, 2, 2]),
    ('no negative centers', [-1, 1, 9, 11], [1, 1, 1, 1], [0, 10], [0, 0, 1, 1]),
    ('single cluster', [-1, 1], [-1, 1], [0], [0, 0]),
]
for name, features, scores, centers, assignments in cases:
    x = torch.tensor(features, dtype=torch.float32).view(-1, 1).requires_grad_()
    y = torch.tensor(scores, dtype=torch.float32)
    metric = fixture(PyMMLCNLoss, 'paper', centers, assignments)
    actual = metric(x, y)
    expected = oracle(x, [4 if s == 1 else 2 for s in scores], centers, assignments, metric.M_0, metric.Delta_M)
    torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-5)
    actual_grad = torch.autograd.grad(actual, (x, metric.M_0, metric.Delta_M), retain_graph=True)
    expected_grad = torch.autograd.grad(expected, (x, metric.M_0, metric.Delta_M))
    for a, e in zip(actual_grad, expected_grad):
        torch.testing.assert_close(a, e, atol=1e-4, rtol=1e-5)
    legacy = fixture(PyMMLCNLoss, 'cluster', centers, assignments)
    original = fixture(official.PyMMLCNLoss, 'cluster', centers, assignments)
    legacy_loss, original_loss = legacy(x, y), original(x, y)
    torch.testing.assert_close(legacy_loss, original_loss, atol=0, rtol=0)
    legacy_grad = torch.autograd.grad(legacy_loss, (x, legacy.M_0, legacy.Delta_M))
    original_grad = torch.autograd.grad(original_loss, (x, original.M_0, original.Delta_M))
    for a, e in zip(legacy_grad, original_grad):
        torch.testing.assert_close(a, e, atol=0, rtol=0)
    if name == 'same-label centers':
        # Audit example: raw inter sums 800 vs 0, weighted by 0.8 and divided by N=6.
        torch.testing.assert_close(actual - legacy_loss, torch.tensor(800 * 0.8 / 6), atol=1e-4, rtol=1e-5)
    print('PASS:', name, '- paper loss/gradients match oracle; cluster matches official exactly')
