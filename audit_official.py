"""Offline source audit. No dataset, BERT download or training required."""
import ast
import argparse
import inspect
import json
from pathlib import Path
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
SRC = ROOT / 'official/MMRest/src'

def definitions(file, namespace):
    tree = ast.parse(file.read_text(encoding='utf-8-sig'))
    tree.body = [n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef))]
    exec(compile(tree, str(file), 'exec'), namespace)

ns = {'torch': torch, 'nn': nn, 'argparse': argparse}
definitions(SRC / 'config.py', ns)
hp = ns['get_args']()
hp.d_tin, hp.d_vin, hp.d_ain, hp.n_class = 768, 20, 5, 1
definitions(SRC / 'modules/encoders.py', ns)
# Replace only the text encoder for counting; all official non-BERT constructors run.
ns['LanguageEmbeddingLayer'] = lambda hp: nn.Identity()
definitions(SRC / 'model.py', ns)
with torch.device('meta'):
    model = ns['MMRest'](hp)
counts = {name: sum(p.numel() for p in module.parameters())
          for name, module in model.named_children()}
active = ['visual_enc', 'acoustic_enc', 'fusion_prj', 'conv_res',
          'getresNet', 'getresNet2', 'getresNet3', 'getresNet4', 'clus_text']
sig = inspect.signature(ns['MMRest'].forward)
bound = sig.bind(None, *range(8), 'METRIC_MODULE')
solver_tree = ast.parse((SRC / 'solver.py').read_text(encoding='utf-8-sig'))
solver = next(n for n in solver_tree.body if isinstance(n, ast.ClassDef) and n.name == 'Solver')
methods = {n.name for n in solver.body if isinstance(n, ast.FunctionDef)}
results = {
    'assumed_input_dimensions': {'text': 768, 'vision': 20, 'audio': 5},
    'count_method': 'Official non-BERT constructors on torch meta device; no training',
    'registered_non_bert_parameters': sum(counts.values()),
    'forward_used_non_bert_parameters': sum(counts[k] for k in active),
    'metric_parameters_k7_d64': (1 + 7) * 64 * 64,
    'module_parameter_counts': counts,
    'evaluation_last_positional_argument_binds_to': next(k for k,v in bound.arguments.items() if v == 'METRIC_MODULE'),
    'missing_variance_logging_method': '_format_cluster_variance_log' not in methods,
    'torch_used_for_audit': torch.__version__,
}
(ROOT / 'audit_results.json').write_text(json.dumps(results, indent=2), encoding='utf-8')
print(json.dumps(results, indent=2))
