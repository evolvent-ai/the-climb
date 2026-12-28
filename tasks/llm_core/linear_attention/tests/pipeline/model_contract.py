"""Trusted fixed-backbone checks; never import the captured candidate source."""
import json


FROZEN_MODEL = dict(d_model=576, d_ff=1536, vocab_size=49152, seq_len=2048,
                    norm_eps=1e-5, init_std=0.041666666666666664,
                    tie_embeddings=True)


def validate_config(config):
    if type(config) is not dict or type(config.get('model')) is not dict:
        raise ValueError('Missing model configuration')
    model = config['model']
    if set(model) != {*FROZEN_MODEL, 'n_layer'}:
        raise ValueError('Unexpected model configuration fields')
    layers = model['n_layer']
    if type(layers) is not int or not 12 <= layers <= 36:
        raise ValueError('Invalid layer count')
    for name, expected in FROZEN_MODEL.items():
        if type(model[name]) is not type(expected) or model[name] != expected:
            raise ValueError(f'Frozen model configuration changed: {name}')
    backend = config.get('fla_tilelang', '0')
    if type(backend) is not str or backend not in ('0', '1'):
        raise ValueError('Invalid saved FLA backend')
    return layers, backend


def validate_checkpoint(checkpoint, metadata):
    """Check the actual CPU checkpoint within the score/state deadline."""
    import torch

    if type(checkpoint) is not dict or type(metadata) is not dict:
        raise ValueError('Invalid checkpoint or training metadata')
    config = checkpoint.get('config')
    recorded = metadata.get('config')
    layers, backend = validate_config(config)
    if validate_config(recorded) != (layers, backend):
        raise ValueError('Checkpoint and metadata model configurations differ')
    if type(metadata.get('n_layer')) is not int or metadata['n_layer'] != layers:
        raise ValueError('Recorded layer count differs from the checkpoint')
    # Missing backend is the historical 0, in either artifact. Other training
    # configuration must agree exactly and be finite JSON values.
    configs = [dict(value, fla_tilelang=backend) for value in (config, recorded)]
    if json.dumps(configs[0], sort_keys=True, allow_nan=False) != json.dumps(
            configs[1], sort_keys=True, allow_nan=False):
        raise ValueError('Checkpoint and metadata training configurations differ')
    raw = checkpoint.get('model')
    if type(raw) is not dict or not all(type(name) is str for name in raw):
        raise ValueError('Invalid checkpoint state dictionary')
    state = {name.replace('._orig_mod', '').removeprefix('_orig_mod.'): value
             for name, value in raw.items()}
    if len(state) != len(raw):
        raise ValueError('Duplicate normalized checkpoint keys')
    expected = {'embed.weight': (49152, 576), 'lm_head.weight': (49152, 576),
                'final_norm.weight': (576,)}
    for layer in range(layers):
        expected.update({f'mixer_norms.{layer}.weight': (576,),
                         f'mlp_norms.{layer}.weight': (576,),
                         f'mlps.{layer}.gate.weight': (1536, 576),
                         f'mlps.{layer}.up.weight': (1536, 576),
                         f'mlps.{layer}.down.weight': (576, 1536)})
    for name, shape in expected.items():
        value = state.get(name)
        if (type(value) is not torch.Tensor or tuple(value.shape) != shape
                or value.layout != torch.strided or not value.is_floating_point()):
            raise ValueError(f'Frozen backbone tensor mismatch: {name}')
    for name in state.keys() - expected.keys():
        parts = name.split('.', 2)
        if (len(parts) != 3 or parts[0] != 'mixers' or not parts[1].isdigit()
                or str(int(parts[1])) != parts[1] or not 0 <= int(parts[1]) < layers
                or not parts[2]):
            raise ValueError(f'Unexpected backbone state: {name}')
    if not torch.equal(state['embed.weight'], state['lm_head.weight']):
        raise ValueError('Frozen tied embeddings differ')
    return layers
