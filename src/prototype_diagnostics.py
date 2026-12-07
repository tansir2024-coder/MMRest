"""Population summaries; weighted memberships are joint probability masses."""
import numpy as np


def summarize_memberships(q, labels, modalities, centers, scale, sentiments):
    q = np.asarray(q, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.float64)
    modalities = np.asarray(modalities)
    mass = q.sum(0)
    occupancy = mass / len(q)
    hard = q.argmax(1)
    modality_mass = np.stack([q[modalities == m].sum(0) for m in range(3)], 1)
    conditional_modality = modality_mass / np.maximum(mass[:, None], 1e-12)
    joint = modality_mass / len(q)
    independent = joint.sum(1, keepdims=True) * joint.sum(0, keepdims=True)
    mask = joint > 0
    mi = float((joint[mask] * np.log(joint[mask] / independent[mask])).sum())
    mean = (q.T @ labels) / np.maximum(mass, 1e-12)
    variance = (q.T @ labels ** 2) / np.maximum(mass, 1e-12) - mean ** 2
    from PyMMLCNLoss import PyMMLCNLoss
    bins = PyMMLCNLoss._label_bin(labels)
    label_mass = np.stack([q[bins == b].sum(0) for b in range(7)], 1)
    d = ((centers[:, None] - centers[None]) ** 2).mean(-1) / scale
    distances = d[np.triu_indices(len(centers), 1)]
    return {'samples_modalities': len(q), 'k': len(mass), 'occupancy': occupancy.tolist(),
            'argmax_counts': np.bincount(hard, minlength=len(mass)).tolist(),
            'effective_usage': float(np.exp(-(occupancy * np.log(np.maximum(occupancy, 1e-12))).sum())),
            'mean_assignment_entropy': float(-(q * np.log(np.maximum(q, 1e-12))).sum(1).mean()),
            'modality_composition_LVA': conditional_modality.tolist(),
            'modality_mutual_information_nats': mi,
            'modality_predictability': float(modality_mass.max(1).sum() / len(q)),
            'sentiment_mean': mean.tolist(), 'sentiment_std': np.sqrt(np.maximum(variance, 0)).tolist(),
            'sentiment_bin_mass': label_mass.tolist(), 'learned_sentiments': sentiments.tolist(),
            'center_distance_scaled_min': float(distances.min()) if len(distances) else None,
            'center_distance_scaled_mean': float(distances.mean()) if len(distances) else None}
