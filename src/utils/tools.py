import torch
import os
import io
import warnings


def save_load_name(args, name=''):
    if args.aligned:
        name = name if len(name) > 0 else 'aligned_model'
    elif not args.aligned:
        name = name if len(name) > 0 else 'nonaligned_model'

    return name + '_' + args.model


def save_model(args, model, name='', allow_network_only=False):
    if not allow_network_only:
        raise ValueError('Network-only save omits MMC/cache; use checkpoint.save_checkpoint')
    warnings.warn('Saving network weights only, not a complete MMRest checkpoint', RuntimeWarning)
    # name = save_load_name(args, name)
    name = 'best_model'
    if not os.path.exists('pre_trained_models'):
        os.mkdir('pre_trained_models')
    torch.save(model.state_dict(), f'pre_trained_models/{name}.pt')


def load_model(args, name='', allow_network_only=False):
    if not allow_network_only:
        raise ValueError('Legacy file lacks MMC/cache/config; use checkpoint.restore_checkpoint for full inference')
    warnings.warn('Loading network weights only; complete MMRest inference is unavailable', RuntimeWarning)
    # name = save_load_name(args, name)
    name = 'best_model'
    with open(f'pre_trained_models/{name}.pt', 'rb') as f:
        buffer = io.BytesIO(f.read())
    model = torch.load(buffer)
    return model


def random_shuffle(tensor, dim=0):
    if dim != 0:
        perm = (i for i in range(len(tensor.size())))
        perm[0] = dim
        perm[dim] = 0
        tensor = tensor.permute(perm)
    
    idx = torch.randperm(t.size(0))
    t = tensor[idx]

    if dim != 0:
        t = t.permute(perm)
    
    return t
