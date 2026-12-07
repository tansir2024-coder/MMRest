"""Three predeclared inference conditions on one frozen adaptive checkpoint."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from diagnose_validation_geometry import summarize, state_hash
from geometry import project_bias


class GeometrySlots:
    """Read-only view: change geometry's slot set without changing gate/state."""
    def __init__(self, metric, indices):
        if not indices or len(set(indices)) != len(indices):
            raise ValueError('Expected nonempty unique slot indices')
        if min(indices) < 0 or max(indices) >= metric.max_clusters:
            raise ValueError('Slot index out of bounds')
        self.metric = metric
        self.indices = list(indices)
        self.gate_mode = metric.gate_mode

    def get_current_clusters_info(self, device):
        m = self.metric
        bins = m._label_bin(m.sentiments[self.indices].detach().cpu().numpy()).tolist()
        return m.centers[self.indices], m.M_0, m.Delta_M[self.indices], len(self.indices), bins, m.beta


def route_details(features_lav, view, projection):
    """Audit the production distance/top-two rule, preserving original slot IDs."""
    centers, m0, delta, k, _, beta = view.get_current_clusters_info(features_lav.device)
    features_lav, centers, m0, delta = [torch.nan_to_num(v) for v in (features_lav, centers, m0, delta)]
    m0 = .5 * (m0 + m0.T)
    dim = features_lav.shape[-1]
    matrices = m0.unsqueeze(0) + delta + beta * torch.eye(dim, device=m0.device, dtype=m0.dtype)
    diff = features_lav[:, None] - centers[None]
    distance = (torch.einsum('bkd,kdf->bkf', diff, matrices) * diff).sum(-1)
    if k >= 2:
        local = distance.topk(2, largest=False).indices
    else:
        local = torch.zeros((len(features_lav), 2), dtype=torch.long, device=features_lav.device)
    r = project_bias(features_lav - centers[local[:, 0]],
                     centers[local[:, 1]] - centers[local[:, 0]], m0, projection)
    if k == 1:
        r = torch.zeros_like(r)
    slots = torch.tensor(view.indices, device=local.device)[local]
    # The production forward concatenates language, acoustic, visual in that order.
    language, acoustic, visual = r.unsqueeze(-1).chunk(3)
    return torch.stack(slots.chunk(3), dim=1), (language + acoustic + visual) / 3


def metrics(y, p):
    y, p = np.asarray(y, dtype=np.float64), np.asarray(p, dtype=np.float64)
    out = {'mae': float(np.abs(p - y).mean())}
    for n, limit in ((5, 2), (7, 3)):
        out['acc' + str(n)] = float((np.round(np.clip(y, -limit, limit)) ==
                                    np.round(np.clip(p, -limit, limit))).mean())
    return out


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def run(checkpoint, output):
    if output.exists():
        raise FileExistsError('Use a new output path; do not overwrite an audit')
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    from config import get_config
    from data_loader import get_loader
    import create_dataset
    from model import MMRest
    from checkpoint import restore_checkpoint
    from soft_prototypes import metric_from_config

    checkpoint = checkpoint.resolve()
    payload = torch.load(checkpoint, map_location='cpu', weights_only=False)
    hp = SimpleNamespace(**payload['config'])
    assert hp.skip_test and hp.selection_rule == 'validation' and hp.use_geometry
    assert hp.dataset == 'mosi' and hp.max_eval_batches == hp.max_train_batches == 0
    assert payload['metric_type'] == 'soft_prototypes' and payload['metric_config']['gate_mode'] == 'sigmoid'
    epoch, selected_mae = payload['epoch'], payload['selection']['best_valid']
    metric_config, metric_type = payload['metric_config'], payload['metric_type']
    del payload
    reads = []
    original_reader = create_dataset.load_pickle

    def guarded(path):
        assert Path(path).name == 'dev.pkl', 'Only the validation cache may be read'
        reads.append(str(path))
        return original_reader(path)

    create_dataset.load_pickle = guarded
    torch.cuda.set_device(0)
    torch.manual_seed(hp.seed)
    torch.cuda.manual_seed_all(hp.seed)
    torch.set_default_tensor_type('torch.cuda.FloatTensor')
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    config = get_config(hp.dataset, 'valid', hp.batch_size)
    if hp.data_path:
        config.dataset_dir = config.data_dir = Path(hp.data_path).resolve() / hp.dataset.upper()
    loader = get_loader(hp, config, shuffle=False)
    model = MMRest(hp).cuda().eval()
    metric = metric_from_config(metric_config, metric_type).cuda().eval()
    restore_checkpoint(checkpoint, model, metric, torch.device('cuda:0'))
    learned_indices = metric.gate_diagnostics()['active_indices']
    assert len(learned_indices) < metric.max_clusters, 'This diagnostic requires a pruned checkpoint'
    learned_view = GeometrySlots(metric, learned_indices)
    all_view = GeometrySlots(metric, list(range(metric.max_clusters)))
    gates_before = metric.gate_diagnostics()
    before = state_hash(model, metric)

    def forbid_loss(*args):
        raise AssertionError('Diagnostic must not call metric training/loss forward')

    hook = metric.register_forward_pre_hook(forbid_loss)
    records, reference_predictions, labels = [], [], []
    max_geometry_identity_error = 0.
    with torch.no_grad():
        for batch in loader:
            text, visual, vlens, audio, alens, y, lengths, tokens, types, mask, ids = batch
            inputs = (text.cuda(), visual.cuda(), audio.cuda(), vlens, alens,
                      tokens.cuda(), types.cuda(), mask.cuda())
            base, ct, cv, ca = model(*inputs, c_sim_loss=None)
            assert not model.geometry_executed
            learned_out = model(*inputs, c_sim_loss=metric)
            learned = learned_out[0]
            assert model.geometry_executed
            learned_bias = model.last_geometry_bias.clone()
            all_out = model(*inputs, c_sim_loss=all_view)
            all_open = all_out[0]
            assert model.geometry_executed
            all_bias = model.last_geometry_bias.clone()
            # Interventions must not change encoder features.
            for original, l, a in zip((ct, cv, ca), learned_out[1:], all_out[1:]):
                torch.testing.assert_close(original, l, atol=0, rtol=0)
                torch.testing.assert_close(original, a, atol=0, rtol=0)
            learned_slots, audited_learned_bias = route_details(torch.cat([ct, ca, cv]), learned_view, hp.projection)
            all_slots, audited_all_bias = route_details(torch.cat([ct, ca, cv]), all_view, hp.projection)
            for pred, bias, audited in ((learned, learned_bias, audited_learned_bias), (all_open, all_bias, audited_all_bias)):
                torch.testing.assert_close(bias, audited, atol=0, rtol=0)
                torch.testing.assert_close(pred, base + hp.gamma * bias, atol=0, rtol=0)
                max_geometry_identity_error = max(max_geometry_identity_error, float((pred - base - hp.gamma*bias).abs().max()))
            reference_predictions.append(learned.cpu())
            labels.append(y.cpu())
            for i in range(len(y)):
                truth = float(y[i])
                predictions = {'learned': float(learned[i]), 'all_open': float(all_open[i]), 'geometry_off': float(base[i])}
                records.append({'id': str(ids[i]), 'truth': truth, 'predictions': predictions,
                                'absolute_errors': {key: abs(value-truth) for key, value in predictions.items()},
                                'gamma_bias_learned': hp.gamma * float(learned_bias[i]),
                                'gamma_bias_all_open': hp.gamma * float(all_bias[i]),
                                'nearest_two_slots_LAV_learned': learned_slots[i].cpu().tolist(),
                                'nearest_two_slots_LAV_all_open': all_slots[i].cpu().tolist(),
                                'pruning_error_change': abs(float(learned[i])-truth) - abs(float(all_open[i])-truth)})
    hook.remove()
    after = state_hash(model, metric)
    assert before == after and gates_before == metric.gate_diagnostics()
    assert not model.training and not metric.training
    assert all(p.grad is None for p in list(model.parameters()) + list(metric.parameters()))
    ref = torch.load(checkpoint.with_suffix('.validation-predictions.pt'), map_location='cpu', weights_only=False)
    predicted, truth_tensor = torch.cat(reference_predictions), torch.cat(labels)
    assert ref['epoch'] == epoch and len(records) == len(loader.dataset) == 229
    torch.testing.assert_close(predicted, ref['predictions'], atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(truth_tensor, ref['truths'], atol=0, rtol=0)
    truths = [r['truth'] for r in records]
    conditions = {name: [r['predictions'][name] for r in records] for name in ('learned', 'all_open', 'geometry_off')}
    comparisons = {}
    for a, b in (('learned', 'all_open'), ('learned', 'geometry_off'), ('all_open', 'geometry_off')):
        comparisons[a + '_minus_' + b] = dict(before=b, after=a, **summarize(truths, conditions[b], conditions[a]))
    removed = sorted(set(all_view.indices) - set(learned_indices))
    changed = np.array([r['nearest_two_slots_LAV_learned'] != r['nearest_two_slots_LAV_all_open'] for r in records])
    touched = np.array([any(j in removed for pair in r['nearest_two_slots_LAV_all_open'] for j in pair) for r in records])
    assert np.array_equal(changed, touched), 'Unexpected top-two change beyond removal'
    for i, row in enumerate(records):
        if not changed[i]:
            assert abs(row['predictions']['learned'] - row['predictions']['all_open']) < 1e-6
    result = {'status': 'passed', 'scope': 'one fixed selected checkpoint, validation-only inference intervention',
              'checkpoint': str(checkpoint), 'checkpoint_sha256': file_hash(checkpoint), 'epoch': epoch,
              'seed': hp.seed, 'samples': len(records), 'gamma': hp.gamma, 'projection': hp.projection,
              'gates': gates_before, 'removed_indices': removed, 'dataset_reads': reads,
              'train_batches': 0, 'test_batches': 0, 'optimizer_steps': 0, 'metric_forward_calls': 0,
              'model_and_metric_state_unchanged': True, 'state_sha256_before': before, 'state_sha256_after': after,
              'max_reference_prediction_difference': float((predicted-ref['predictions']).abs().max()),
              'max_geometry_identity_roundoff': max_geometry_identity_error,
              'conditions': {name: metrics(truths, p) for name, p in conditions.items()},
              'comparisons': comparisons, 'nearest_pair_changed_samples': int(changed.sum()),
              'removed_slot_used_in_all_open_top_two_by_modality_LAV': {
                  modality: sum(any(j in removed for j in r['nearest_two_slots_LAV_all_open'][i]) for r in records)
                  for i, modality in enumerate(('language', 'acoustic', 'visual'))},
              'top_10_improved': sorted([r for r in records if r['pruning_error_change'] < -1e-7], key=lambda r: r['pruning_error_change'])[:10],
              'top_10_harmed': sorted([r for r in records if r['pruning_error_change'] > 1e-7], key=lambda r: -r['pruning_error_change'])[:10],
              'samples_detail': records,
              'source_sha256': {str(p.relative_to(ROOT)): file_hash(p) for p in
                  [Path(__file__).resolve(), ROOT/'scripts/diagnose_validation_geometry.py', ROOT/'src/model.py',
                   ROOT/'src/soft_prototypes.py', ROOT/'src/checkpoint.py']},
              'limitations': ['selected validation checkpoint, not held-out evidence',
                              'one seed and one checkpoint; no fixed-k training comparison',
                              'all-open restores geometry candidates only, not training history or a soft geometry rule',
                              'no conclusion about the unavailable GateD/GateD0 final-epoch parameter state']}
    assert abs(result['conditions']['learned']['mae'] - selected_mae) < 1e-6
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps({k: result[k] for k in ('status', 'conditions', 'comparisons', 'nearest_pair_changed_samples',
                                           'removed_slot_used_in_all_open_top_two_by_modality_LAV')}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(args.checkpoint, args.output)
