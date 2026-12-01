import os
import argparse
from datetime import datetime
from collections import defaultdict
from datetime import datetime
from pathlib import Path
import pprint
from torch import optim
import torch.nn as nn

# path to a pretrained word embedding file
word_emb_path = '/mnt/g/Pretrained Model/Glove/glove.840B.300d/glove.840B.300d.txt'
assert (word_emb_path is not None)

# username=lvzhao_a
username = Path.home().name
# project_dir==/media/data2/zhukang/first_pro/Multimodal-Infomax-main
project_dir = Path(__file__).resolve().parent.parent
# sdk_dir==/media/data2/zhukang/first_pro/Multimodal-Infomax-main/CMU-MultimodalSDK
sdk_dir = project_dir.joinpath('CMU-MultimodalSDK')
print(sdk_dir)
# data_dir==/media/data2/zhukang/first_pro/Multimodal-Infomax-main/datasets
data_dir = project_dir.joinpath('official', 'MMRest', 'datasets')
data_dict = {'mosi': data_dir.joinpath('MOSI'), 'mosei': data_dir.joinpath(
    'MOSEI'), 'ur_funny': data_dir.joinpath('UR_FUNNY')}
optimizer_dict = {'RMSprop': optim.RMSprop, 'Adam': optim.Adam}
activation_dict = {'elu': nn.ELU, "hardshrink": nn.Hardshrink, "hardtanh": nn.Hardtanh,
                   "leakyrelu": nn.LeakyReLU, "prelu": nn.PReLU, "relu": nn.ReLU, "rrelu": nn.RReLU,
                   "tanh": nn.Tanh}

output_dim_dict = {
    'mosi': 1,
    'mosei': 1,
    'mosei_senti': 1,
}

criterion_dict = {
    'mosi': 'L1Loss',
    'mosei': 'L1Loss',
    'iemocap': 'CrossEntropyLoss',
    'ur_funny': 'CrossEntropyLoss'
}


def get_args():
    parser = argparse.ArgumentParser(
        description='MOSI-and-MOSEI Sentiment Analysis')
    parser.add_argument('-f', default='', type=str)
    parser.add_argument('--selection_rule', choices=['validation', 'official_joint'],
                        default='validation', help='checkpoint selection protocol')
    parser.add_argument('--triplet_rule', choices=['cluster', 'paper'], default='cluster',
                        help='inter-cluster triplets: official assignments or paper sentiment labels')
    parser.add_argument('--use_mmc', type=str2bool, default=None)
    parser.add_argument('--use_geometry', type=str2bool, default=True)
    parser.add_argument('--mmc_reduction', choices=['mean_n', 'sum'], default='mean_n')
    parser.add_argument('--eta', type=float, default=0.01)
    parser.add_argument('--gamma', type=float, default=0.05)
    parser.add_argument('--projection', choices=['fig2', 'eq20'], default='fig2')
    parser.add_argument('--cluster_seed', type=int, default=0)
    parser.add_argument('--seed_protocol', choices=['complete', 'legacy_torch'], default='complete')
    parser.add_argument('--run_dir', type=str, default=None)
    parser.add_argument('--resume', type=str, default=None, help='resume a v2 validation-best checkpoint at an epoch boundary')
    parser.add_argument('--max_train_batches', type=int, default=0, help='smoke only; 0 uses all batches')
    parser.add_argument('--max_eval_batches', type=int, default=0, help='smoke only; 0 uses all batches')

    # Tasks
    parser.add_argument('--dataset', type=str, default='mosi', choices=['mosi', 'mosei'],
                        help='dataset to use (default: mosei)')
    parser.add_argument('--data_path', type=str, default=None,
                        help='path for storing the dataset')

    # Dropouts
    parser.add_argument('--dropout_a', type=float, default=0.1,
                        help='dropout of acoustic LSTM out layer')
    parser.add_argument('--dropout_v', type=float, default=0.1,
                        help='dropout of visual LSTM out layer')
    parser.add_argument('--dropout_prj', type=float, default=0.1,
                        help='dropout of projection layer')

    # Architecture
    # action=‘store_true’，
    parser.add_argument('--multiseed', action='store_true',
                        help='training using multiple seed')
    parser.add_argument('--contrast', type=str2bool, default=None,
                        help='deprecated alias for use_mmc; does not control geometry')
    parser.add_argument('--add_va', default=True,
                        help='if add va MMILB module')
    parser.add_argument('--n_layer', type=int, default=1,
                        help='number of layers in LSTM encoders (default: 1)')
    parser.add_argument('--cpc_layers', type=int, default=1,
                        help='number of layers in CPC NCE estimator (default: 1)')
    parser.add_argument('--d_vh', type=int, default=64,
                        help='hidden size in visual rnn')
    parser.add_argument('--d_ah', type=int, default=64,
                        help='hidden size in acoustic rnn')
    parser.add_argument('--d_vout', type=int, default=64,
                        help='output size in visual rnn')
    parser.add_argument('--d_aout', type=int, default=64,
                        help='output size in acoustic rnn')
    parser.add_argument('--bidirectional', action='store_true',
                        help='Whether to use bidirectional rnn')
    parser.add_argument('--d_prjh', type=int, default=128,
                        help='hidden size in projection network')
    parser.add_argument('--pretrain_emb', type=int, default=768,
                        help='dimension of pretrained model output')

    # Activations
    parser.add_argument('--mmilb_mid_activation', type=str, default='ReLU',
                        help='Activation layer type in the middle of all MMILB modules')
    parser.add_argument('--mmilb_last_activation', type=str, default='Tanh',
                        help='Activation layer type at the end of all MMILB modules')
    parser.add_argument('--cpc_activation', type=str, default='Tanh',
                        help='Activation layer type in all CPC modules')

    # MMRest settings
    parser.add_argument('--k', type=int, default=None,
                        help='number of cluster centers (default: 7)')
    parser.add_argument('--v1', type=float, default=None,
                        help='weight for total_inter (default: 0.8)')
    parser.add_argument('--v2', type=float, default=None,
                        help='weight for Fibonacci (default: 1.0)')
    parser.add_argument('--xi', type=float, default=None,
                        help='weight for inter_margin (default: 3.0)')
    parser.add_argument('--alpha_', type=float, default=None,
                        help='weight for adaptive margin between cluster centers (default: 1.0)')


    # Training Setting
    parser.add_argument('--batch_size', type=int, default=None, metavar='N',
                        help='batch size (mosi: 64, mosei: 128)')
    parser.add_argument('--clip', type=float, default=1.0,
                        help='gradient clip value (default: 0.8)')
    parser.add_argument('--lr_main', type=float, default=1e-4,
                        help='initial learning rate for main model parameters (default: 1e-3)')
    parser.add_argument('--lr_bert', type=float, default=5e-5,
                        help='initial learning rate for bert parameters (default: 5e-5)')
    parser.add_argument('--lr_mmilb', type=float, default=1e-4,
                        help='initial learning rate for mmilb parameters (default: 1e-3)')
    parser.add_argument('--alpha', type=float, default=0.05,
                        help='weight for CPC NCE estimation item (default: 0.1)')
    parser.add_argument('--beta', type=float, default=0.05,
                        help='weight for lld item (default: 0.1)')
    parser.add_argument('--nce2', type=float, default=0.05,
                        help='weight for CPC NCE estimation item (default: 0.1)')
    parser.add_argument('--nce3', type=float, default=0.05,
                        help='weight for lld item (default: 0.1)')

    parser.add_argument('--weight_decay_main', type=float, default=1e-4,
                        help='L2 penalty factor of the main Adam optimizer')
    parser.add_argument('--weight_decay_bert', type=float, default=1e-4,
                        help='L2 penalty factor of the main Adam optimizer')
    parser.add_argument('--weight_decay_club', type=float, default=1e-4,
                        help='L2 penalty factor of the main Adam optimizer')

    parser.add_argument('--optim', type=str, default='Adam',
                        help='optimizer to use (default: Adam)')
    parser.add_argument('--num_epochs', type=int, default=200,
                        help='number of epochs (default: 40)')
    parser.add_argument('--when', type=int, default=20,
                        help='when to decay learning rate (default: 20)')
    parser.add_argument('--patience', type=int, default=10,
                        help='when to stop training if best never change')
    parser.add_argument('--update_batch', type=int, default=1,
                        help='update batch interval')

    # Logistics
    parser.add_argument('--log_interval', type=int, default=100,
                        help='frequency of result logging (default: 100)')
    parser.add_argument('--seed', type=int, default=1111,
                        help='random seed')

    # Dropouts
    parser.add_argument('--attn_dropout', type=float, default=0.1,
                        help='attention dropout')
    parser.add_argument('--attn_dropout_a', type=float, default=0.0,
                        help='attention dropout (for audio)')
    parser.add_argument('--attn_dropout_v', type=float, default=0.0,
                        help='attention dropout (for visual)')
    parser.add_argument('--relu_dropout', type=float, default=0.1,
                        help='relu dropout')
    parser.add_argument('--embed_dropout', type=float, default=0.25,
                        help='embedding dropout')
    parser.add_argument('--res_dropout', type=float, default=0.1,
                        help='residual block dropout')
    parser.add_argument('--out_dropout', type=float, default=0.0,
                        help='output layer dropout')

    parser.add_argument('--num_heads', type=int, default=4,
                        help='number of heads for the transformer network (default: 5)')
    parser.add_argument('--layers', type=int, default=3,
                        help='number of layers in the network (default: 5)')
    parser.add_argument('--embed_dim', type=int, default=64,
                        help='number of layers in the network (default: 5)')
    # self.embed_dim = hp.embed_dim
    # self.num_heads = hp.num_heads
    # self.layers = hp.layers
    parser.add_argument('--attn_mask', default=True,
                        help='use attention mask for Transformer (default: true)')
    # self.attn_mask = hp.attn_mask

    args = parser.parse_args()
    defaults = dict(zip(('k', 'v1', 'v2', 'xi', 'alpha_', 'batch_size'),
                        (7, .8, 1., 3., 1., 64) if args.dataset == 'mosi' else (10, .7, .5, 70., .7, 128)))
    for key, value in defaults.items():
        if getattr(args, key) is None:
            setattr(args, key, value)
    if args.contrast is not None:
        if args.use_mmc is not None and args.use_mmc != args.contrast:
            parser.error('contrast conflicts with use_mmc')
        print('Deprecated --contrast maps to --use_mmc only.')
        args.use_mmc = args.contrast
    if args.use_mmc is None:
        args.use_mmc = True
    if args.multiseed:
        parser.error('Use scripts/run_mosi_matrix.py for multi-seed experiments')
    if min(args.batch_size, args.update_batch, args.num_epochs, args.patience, args.k) < 1:
        parser.error('batch_size, update_batch, epochs, patience and k must be positive')
    if min(args.max_train_batches, args.max_eval_batches, args.eta, args.gamma) < 0:
        parser.error('batch limits and loss/prediction weights must be nonnegative')
    return args


def str2bool(v):
    """string to boolean"""
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')


class Config(object):
    def __init__(self, data, mode='train'):
        """Configuration Class: set kwargs as class attributes with setattr"""
        self.dataset_dir = data_dict[data.lower()]
        self.sdk_dir = sdk_dir
        self.mode = mode
        # Glove path
        self.word_emb_path = word_emb_path

        # Data Split ex) 'train', 'valid', 'test'
        # data_dir==/media/data2/zhukang/first_pro/Multimodal-Infomax-main/datasets/MOSI
        self.data_dir = self.dataset_dir

    def __str__(self):
        """Pretty-print configurations in alphabetical order"""
        config_str = 'Configurations\n'
        config_str += pprint.pformat(self.__dict__)
        return config_str


def get_config(dataset='mosi', mode='train', batch_size=32):
    config = Config(data=dataset, mode=mode)

    config.dataset = dataset
    config.batch_size = batch_size

    return config
