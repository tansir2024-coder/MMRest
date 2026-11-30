"""Validate official MOSI data and load the local BERT checkpoint offline."""
import hashlib
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import BertModel, BertTokenizer

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'official/MMRest/datasets/MOSI'
BERT = ROOT / 'pretrained/bert-base-uncased'


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def main():
    with (DATA / 'mosi_data_noalign.pkl').open('rb') as stream:
        dataset = pickle.load(stream)
    csv = pd.read_csv(DATA / 'MOSI-label.csv', dtype={'video_id': str, 'clip_id': str})
    keys = csv['video_id'] + '_' + csv['clip_id']
    assert keys.is_unique
    lookup = csv.set_index(keys)
    report = {'dataset': 'CMU-MOSI', 'csv_rows': len(csv), 'splits': {}, 'files': []}
    seen = set()
    expected = {'train': 1284, 'valid': 229, 'test': 686}
    for split, count in expected.items():
        part = dataset[split]
        ids = [x.decode('utf-8') if isinstance(x, bytes) else str(x)
               for x in np.asarray(part['id'])[:, 0]]
        assert len(ids) == count and len(set(ids)) == count
        assert not seen.intersection(ids)
        seen.update(ids)
        assert set(ids).issubset(lookup.index)
        rows = lookup.loc[ids]
        labels = np.asarray(part['labels']).reshape(count, -1)
        assert labels.shape[1] == 1
        assert np.isfinite(labels).all() and (np.abs(labels) <= 3).all()
        assert np.allclose(labels[:, 0], rows['label'].to_numpy(), atol=1e-5)
        assert set(rows['mode']) == {split}
        assert rows['text'].notna().all() and rows['text'].str.strip().ne('').all()
        stats = {'samples': count, 'label_shape': list(labels.shape),
                 'id_label_split_text_checks': 'passed'}
        for modality in ['vision', 'audio']:
            values = np.asarray(part[modality])
            assert values.ndim == 3 and values.shape[0] == count
            lengths = values.shape[1] - (np.sum(values, axis=-1) == 0).sum(axis=1)
            stats[modality] = {'shape': list(values.shape),
                               'nonfinite_values': int((~np.isfinite(values)).sum()),
                               'zero_length_samples': int((lengths == 0).sum())}
        report['splits'][split] = stats
    assert len(seen) == len(csv) == 2199
    for path in [DATA / 'mosi_data_noalign.pkl', DATA / 'MOSI-label.csv']:
        report['files'].append({'path': path.relative_to(ROOT).as_posix(),
                                'bytes': path.stat().st_size, 'sha256': sha256(path)})
    for path in sorted(BERT.iterdir()):
        if path.is_file():
            report['files'].append({'path': path.relative_to(ROOT).as_posix(),
                                    'bytes': path.stat().st_size, 'sha256': sha256(path)})
    assert sha256(BERT / 'model.safetensors') == '68d45e234eb4a928074dfd868cead0219ab85354cc53d20e772753c6bb9169d3'
    tokenizer = BertTokenizer.from_pretrained(str(BERT), local_files_only=True)
    model = BertModel.from_pretrained(str(BERT), local_files_only=True).eval().cuda()
    tokens = tokenizer('This movie is interesting.', return_tensors='pt', max_length=50,
                       truncation=True, padding='max_length').to('cuda')
    with torch.no_grad():
        hidden = model(**tokens).last_hidden_state
    assert hidden.shape == (1, 50, 768) and torch.isfinite(hidden).all()
    report['bert'] = {'repository': 'google-bert/bert-base-uncased',
                      'revision': '86b5e0934494bd15c9632b12f734a8a67f723594',
                      'offline_cuda_forward': 'passed', 'output_shape': list(hidden.shape)}
    report['sources'] = {
        'dataset_folder': 'https://drive.google.com/drive/folders/1zEykzszVY1h8QRotCLQSK1qzTrePa_6P',
        'csv_id': '15OLx-t3MJ6rOaFqtPR1tb8LqiUG39czQ',
        'pkl_id': '1i_IK8-HuQSvC9xuewvQhFOWPUhSMcsgn'}
    (ROOT / 'data-check.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
