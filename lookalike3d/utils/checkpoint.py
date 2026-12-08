import torch


def load_state_dict(model, state_dict, prefix=None):
    '''
    Copy weights from state_dict into model, reporting mismatches instead of raising.
    prefix: prefix to strip from the state_dict keys (e.g. "model." for Lightning checkpoints)
    returns: (ignored, missing, shape_diff) lists of parameter names
        ignored    = in state_dict but not in the model
        missing    = in the model but not in state_dict
        shape_diff = in both, but with different shapes (not copied)
    '''
    own_state = model.state_dict()
    ignored_list, missing_list, shape_diff_list = [], [], []
    loaded = set()

    for name, param in state_dict.items():
        if prefix is not None and name.startswith(prefix):
            name = name[len(prefix):]
        if name not in own_state:
            ignored_list.append(name)
            continue
        if param.size() != own_state[name].size():
            shape_diff_list.append(name)
            continue
        own_state[name].copy_(param)
        loaded.add(name)

    for name in own_state.keys():
        if name not in loaded and name not in shape_diff_list:
            missing_list.append(name)

    return ignored_list, missing_list, shape_diff_list


def load_model_weights(model, ckpt_path, prefix='model.', strict=True):
    '''
    Load a Lightning checkpoint (or a plain state dict) into the pair classifier `model`.
    strict: raise if any key is ignored, missing or has a different shape.
    '''
    print(f'Loading model weights from {ckpt_path}')
    state_dict = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    if 'state_dict' in state_dict:
        state_dict = state_dict['state_dict']
    ignored, missing, shape_diff = load_state_dict(model, state_dict, prefix=prefix)
    for name, lst in (('ignored', ignored), ('missing', missing), ('with shape difference', shape_diff)):
        if lst:
            print(f'Num keys {name}: {len(lst)}: {lst[:10]}{" ..." if len(lst) > 10 else ""}')
    if strict and (ignored or missing or shape_diff):
        raise ValueError('strict_load is true, but found ignored/missing/mismatched keys in the checkpoint')
    return ignored, missing, shape_diff
