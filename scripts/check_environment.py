"""Check real CUDA execution and official modules without data or BERT downloads."""
import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
import torch
import torchvision
import transformers
from transformers import BertConfig, BertModel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'official/MMRest/src'))
from modules.encoders import RNNEncoder
from PyMMLCNLoss import PyMMLCNLoss
from optimizers import PSDAdam
from solver import Solver


def main():
    assert sys.prefix != sys.base_prefix, 'Use the project virtual environment'
    assert torch.cuda.is_available(), 'CUDA is unavailable'
    torch.manual_seed(1111)
    device = torch.device('cuda:0')
    # Real CUDA forward and backward with a tiny randomly initialized BERT.
    bert = BertModel(BertConfig(vocab_size=100, hidden_size=32,
                     num_hidden_layers=1, num_attention_heads=4,
                     intermediate_size=64)).to(device)
    tokens = torch.randint(0, 100, (2, 8), device=device)
    bert(tokens).last_hidden_state.square().mean().backward()
    assert bert.embeddings.word_embeddings.weight.grad is not None
    rnn = RNNEncoder(5, 64, 64, num_layers=1, dropout=0).to(device)
    out, _ = rnn(torch.randn(6, 4, 5, device=device), torch.tensor([6, 5, 4, 3]))
    assert out.shape == (4, 64)
    # Exercise sklearn CPU clustering, CUDA metric loss and PSD projection.
    features = torch.randn(24, 64, device=device, requires_grad=True)
    labels = torch.linspace(-3, 3, 24, device=device)
    metric = PyMMLCNLoss(v1=0.8, v2=1.0, xi=3.0, alpha_=1.0, max_clusters=7)
    metric._ensure_params(64, device)
    optimizer = PSDAdam(metric.parameters(), lr=1e-4)
    loss = metric(features, labels)
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(features.grad).all()
    optimizer.step()
    for p in metric.parameters():
        assert torch.isfinite(p).all()
        assert torch.linalg.eigvalsh(p.detach()).min() >= -1e-5
    centers, _, _, k, _, _ = metric.get_current_clusters_info(device)
    assert centers.shape == (k, 64)
    torch.cuda.synchronize()
    report = {
        'python': platform.python_version(), 'platform': platform.platform(),
        'torch': torch.__version__, 'torchvision': torchvision.__version__,
        'cuda_runtime': torch.version.cuda, 'gpu': torch.cuda.get_device_name(0),
        'numpy': np.__version__, 'pandas': pd.__version__,
        'scipy': scipy.__version__, 'scikit_learn': sklearn.__version__,
        'transformers': transformers.__version__,
        'checks': ['dependency imports', 'CUDA BERT forward/backward',
                   'official RNN forward', 'official MMC forward/backward',
                   'official PSDAdam step', 'metric PSD and finite values'],
        'synthetic_mmc_loss': loss.item(), 'cluster_count': k,
        'scope': 'Environment smoke test only; no pretrained weights, dataset or full training.'
    }
    target = ROOT / 'environment-check.json'
    target.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
