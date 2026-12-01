"""Explicit alternatives for the unresolved Figure 2 / Eq. (20) numerator."""
import torch


def project_bias(u, v, metric, formula='fig2'):
    if formula not in ('fig2', 'eq20'):
        raise ValueError('Unknown projection formula')
    numerator = ((u @ metric) * (v if formula == 'fig2' else u)).sum(-1)
    denominator = torch.sqrt(torch.nan_to_num(((v @ metric) * v).sum(-1)).clamp_min(1e-12))
    return torch.nan_to_num(torch.nan_to_num(numerator) / denominator)
