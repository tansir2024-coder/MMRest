"""Paired capacity study: keep exploratory and new-seed evidence separate."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics

import torch

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def stats(values):
    return {'values':values, 'mean':statistics.mean(values),
            'std_sample_ddof1':statistics.stdev(values) if len(values)>1 else None}


def contrasts(table, seeds):
    pairs = [('GateS','Fixed6S'), ('GateS','Fixed7S'), ('Fixed6S','Fixed7S')]
    out = {}
    for a,b in pairs:
        differences = [table[a][s]['best']['mae']-table[b][s]['best']['mae'] for s in seeds]
        out[a+'_minus_'+b] = dict(stats(differences), seeds=seeds,
                                 improved_seeds=sum(v<0 for v in differences), total_seeds=len(seeds))
    return out


def finite(value):
    if isinstance(value,dict):
        for v in value.values(): finite(v)
    elif isinstance(value,list):
        for v in value: finite(v)
    elif isinstance(value,float):
        assert math.isfinite(value)


def snapshot_metadata(path, epoch, role, k):
    payload = torch.load(path,map_location='cpu',weights_only=False)
    assert payload['epoch'] == epoch
    assert payload['selection']['rule'] == ('validation' if role=='best' else 'validation_last')
    assert payload['clusters']['count'] == k
    assert payload['optimizer_main']['state'] and payload['optimizer_metric']['matrix']['state']
    assert payload['optimizer_metric']['prototype']['state']
    if payload['metric_config'].get('gate_mode','none') != 'none':
        assert 'gate' in payload['optimizer_metric']
    assert payload['loader_states']['train'] is not None and payload['loader_states']['valid'] is not None
    assert payload['reference_test_predictions'] is payload['reference_test_truths'] is None
    return {'epoch':epoch, 'rule':payload['selection']['rule'], 'format_version':payload['format_version'],
            'full_optimizer_and_loader_state_present':True}


def summarize(plan_path):
    plan = read(plan_path)
    seeds,new_seeds = plan['spec']['seeds'],plan['spec']['new_seeds']
    assert seeds == [1111,4444,5555] and new_seeds == [4444,5555]
    assert len(plan['runs']) == 9 and all(r['status']=='passed' for r in plan['runs'])
    table = {name:{} for name in ('Fixed7S','Fixed6S','GateS')}
    inits,traces,configs = {},{},{}
    truth_reference = None
    source_differences = {}
    reload_count = 0
    for row in plan['runs']:
        variant,seed,run = row['variant'],row['seed'],Path(row['run_dir'])
        cfg,result,trace = read(run/'config.json'),read(run/'result.json'),read(run/'epoch-trace.json')
        cfg.setdefault('save_last_checkpoint',False)
        assert all(cfg.get(k)==v for k,v in row['config'].items())
        assert cfg['skip_test'] and cfg['n_train']==1284 and cfg['n_valid']==229
        assert len(trace)==12 and result['stats']['train_batches']==252 and result['stats']['test_batches']==0
        assert result['stats']['main_steps']==252 and result['stats']['metric_steps']==231
        assert result['metrics_split']=='validation' and not result['smoke_only']
        assert not list(run.glob('*.test-predictions.pt'))
        finite(trace)
        best = min([t for t in trace if t['prototype_initialized']],key=lambda t:t['valid_mae'])
        assert best['epoch'] == result['metrics']['best_epoch']
        assert abs(best['valid_mae']-result['metrics']['mae'])<1e-6
        roles = {}
        for role,path in row['reload_reports'].items():
            reload_count += 1
            reload = read(path)
            finite(reload)
            epoch = best['epoch'] if role=='best' else 12
            assert reload['status']=='passed' and reload['epoch']==epoch and reload['samples']==229
            assert reload['metric_state_unchanged'] and reload['max_prediction_difference']==0
            assert {Path(p).name for p in reload['dataset_reads']} == {'train.pkl','dev.pkl'}
            assert reload['train_argmax']['samples_modalities']==3852
            assert abs(reload['mae']-trace[epoch-1]['valid_mae'])<1e-6
            pred = torch.load(run/(role+'.validation-predictions.pt'),map_location='cpu',weights_only=False)
            assert pred['epoch']==epoch
            if truth_reference is None: truth_reference=pred['truths']
            torch.testing.assert_close(pred['truths'],truth_reference,atol=0,rtol=0)
            gates = reload.get('gates')
            active_k = gates['active_k'] if gates else cfg['k']
            snap = snapshot_metadata(run/(role+'.pt'),epoch,role,active_k)
            roles[role] = dict(snap, mae=trace[epoch-1]['valid_mae'], acc5=reload['acc5'],acc7=reload['acc7'],
                               active_k=active_k,gates=gates, max_reload_prediction_difference=0.,
                               argmax_modality_predictability=reload['train_argmax']['modality_predictability'],
                               effective_usage=reload['train_weighted']['effective_usage'])
        last_pop = trace[-1]['prototype_full_train']
        last_gates = last_pop.get('gates')
        if 'last' in roles:
            assert roles['last']['gates'] == last_gates
            meta = read(run/'last-checkpoint.json')
            assert meta['epoch']==12 and meta['best_epoch']==best['epoch']
        else:
            assert row['reused'], 'Every new run must preserve and verify last state'
        gate_trajectory = []
        if cfg['prototype_gate'] != 'none':
            for t in trace:
                if not t['prototype_initialized']: continue
                g = t['prototype_full_train']['gates']
                expected = min(1.,max(0.,(t['epoch']-cfg['prototype_gate_start_epoch']+1)/cfg['prototype_gate_ramp_epochs']))
                assert abs(g['strength']-expected)<1e-6
                assert g['active_indices'][0]==0 and g['active_k']==len(g['active_indices'])>=1
                assert t['prototype_first_train_batch_gradient_norms_eta_scaled']['task']['gate_logits']==0
                gate_trajectory.append(dict(epoch=t['epoch'],**g))
        source = read(run/'source.json')['sha256']
        differences = [p for p,h in plan['source_sha256'].items() if source.get(p)!=h]
        if row['reused']:
            assert {p.replace('\\','/') for p in differences} <= {'src/config.py','src/solver.py'}
        else: assert not differences
        source_differences[variant+'/'+str(seed)] = differences
        table[variant][seed] = dict(roles,reused=row['reused'],run_dir=str(run),
                                   last_trace_mae=trace[-1]['valid_mae'],last_trace_gates=last_gates,
                                   last_trace_active_k=last_gates['active_k'] if last_gates else cfg['k'],
                                   gate_trajectory=gate_trajectory)
        inits.setdefault(seed,{})[variant]=read(run/'prototype-initialization.json')
        traces.setdefault(seed,{})[variant]=trace
        configs.setdefault(seed,[]).append({k:v for k,v in cfg.items() if k not in
            ('run_dir','k','prototype_gate','save_last_checkpoint')})
    for seed in seeds:
        assert all(c==configs[seed][0] for c in configs[seed])
        initial = inits[seed]
        assert initial['Fixed7S']==initial['GateS']
        assert len({v['feature_sha256'] for v in initial.values()})==1
        assert all(v['train_modality_samples']==3852 for v in initial.values())
        assert initial['Fixed6S']['centers_sha256']!=initial['Fixed7S']['centers_sha256']
        for name in table:
            for key in ('train_loss','valid_mae'):
                assert traces[seed][name][0][key]==traces[seed]['Fixed7S'][0][key]
        for epoch_index in (1,2):
            for key in ('train_loss','valid_mae'):
                assert traces[seed]['Fixed7S'][epoch_index][key]==traces[seed]['GateS'][epoch_index][key]
    for path,digest in plan['source_sha256'].items():
        assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==digest
    assert reload_count==16
    summaries = {name:{metric:stats([table[name][s]['best'][metric] for s in seeds])
                       for metric in ('mae','acc5','acc7','active_k')} for name in table}
    new_summary = {name:stats([table[name][s]['best']['mae'] for s in new_seeds]) for name in table}
    return {'status':'passed','scope':plan['scope'],'seeds':seeds,'new_seeds':new_seeds,
            'analysis_script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'exploratory_seed':1111,'all_seeds_best_summary':summaries,'new_seeds_best_mae_summary':new_summary,
            'all_seeds_paired_contrasts':contrasts(table,seeds),'new_seeds_paired_contrasts':contrasts(table,new_seeds),
            'rows':table,'independent_reloads':reload_count,'test_batches':0,
            'paired_warmup_and_preinitialization_features_exact':True,
            'Fixed7S_and_GateS_initial_centers_and_pre_gate_epochs_exact':True,
            'k6_initial_centers_differ_from_k7':True,
            'validation_truth_sha256':hashlib.sha256(truth_reference.numpy().tobytes()).hexdigest(),
            'source_differences_for_reused_cells':source_differences,
            'limitations':['two new seeds and one reused exploratory seed; 12-epoch budget',
                          'validation selected results; no independent generalization claim',
                          'GateS best active k can differ by seed; do not label it fixed k=6',
                          'k=6 initialization and training trajectory differ from gated candidates',
                          'older Fixed7S/1111 and GateS/1111 have no separately saved last snapshots; last statistics use their traces',
                          'gates still have no direct task-prediction gradient']}


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--plan',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    report=summarize(args.plan)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps({k:report[k] for k in ('all_seeds_best_summary','new_seeds_paired_contrasts','all_seeds_paired_contrasts')},indent=2))
