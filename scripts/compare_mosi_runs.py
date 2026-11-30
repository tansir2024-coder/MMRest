"""Extract final selected-checkpoint metrics, without cherry-picking epochs."""
import argparse
import json
import re
from pathlib import Path


def parse(path):
    # PowerShell console redirection may use a BOM; training logs use UTF-8.
    raw = Path(path).read_bytes()
    text = raw.decode('utf-16' if raw[:2] in (b'\xff\xfe', b'\xfe\xff') else 'utf-8-sig')
    epochs = [{'epoch': int(e), 'seconds': float(t), 'valid_mae': float(v),
               'test_mae': float(x) if x else None}
              for e, t, v, x in re.findall(
                  r'Epoch\s+(\d+) \| Time ([\d.]+) sec \| Valid Loss ([\d.]+)(?: \| Test Loss ([\d.]+))?', text)]
    match = list(re.finditer(r'Best epoch: (\d+)', text))[-1]
    final = text[match.end():]
    metric_patterns = {'mae': r'MAE:\s+([\d.]+)', 'corr': r'Correlation Coefficient:\s+([\d.]+)',
                       'acc5': r'mult_acc_5:\s+([\d.]+)', 'acc7': r'mult_acc_7:\s+([\d.]+)'}
    metrics = {k: float(re.search(pattern, final).group(1)) for k, pattern in metric_patterns.items()}
    for prefix, pattern in [('f1', r'F1 score all/non0: ([\d.]+)/([\d.]+)'),
                            ('acc2', r'Accuracy all/non0: ([\d.]+)/([\d.]+)')]:
        values = re.search(pattern, final)
        metrics[prefix + '_all'] = float(values.group(1))
        metrics[prefix + '_non0'] = float(values.group(2))
    return {'log': str(path), 'epochs_completed': len(epochs), 'selected_epoch': int(match.group(1)),
            'metrics': metrics, 'epochs': epochs,
            'geometry_fallback_warnings': text.count('几何预测失败')}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('baseline')
    parser.add_argument('candidate')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    baseline, candidate = parse(args.baseline), parse(args.candidate)
    paper = {'mae': .683, 'corr': .802, 'acc5': .5642, 'acc7': .4898,
             'acc2_all': .8464, 'acc2_non0': .8678, 'f1_all': .8475, 'f1_non0': .8689}
    report = {'baseline': baseline, 'candidate': candidate, 'paper_mosi_table1': paper,
              'candidate_minus_baseline': {k: candidate['metrics'][k] - v for k, v in baseline['metrics'].items()},
              'candidate_minus_paper': {k: candidate['metrics'][k] - v for k, v in paper.items()}}
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in report.items() if k not in ['baseline', 'candidate']}, indent=2))
    print('Selected epochs:', baseline['selected_epoch'], candidate['selected_epoch'])
