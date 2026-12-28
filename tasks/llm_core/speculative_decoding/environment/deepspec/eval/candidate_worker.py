"""Draft hooks in the candidate jail; sampling and verification stay outside."""
import argparse
import importlib
import sys
from types import SimpleNamespace

import torch

from deepspec.eval import wire


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ckpt', required=True)
    parser.add_argument('--device', type=int, required=True)
    args = parser.parse_args()
    control = sys.stdout.buffer
    sys.stdout = sys.stderr
    device = torch.device('cuda', args.device)
    torch.cuda.set_device(device)
    # Disable dynamo during eval so every weight read is metered faithfully.
    torch._dynamo.config.disable = True
    from deepspec.eval.harness_sampler import ActiveWeightBudgetTracker, ShapeContractError
    modeling = importlib.import_module('draft_algo.modeling')
    ops = importlib.import_module('draft_algo.draft_ops')
    model = modeling.MODEL_CLASS.from_pretrained(
        args.ckpt, dtype=torch.bfloat16, attn_implementation='sdpa').to(device).eval()
    from deepspec.evaluate import _unused_checkpoint_keys
    unused = _unused_checkpoint_keys(args.ckpt, model)
    if unused:
        raise ValueError(f'checkpoint tensors absent from model: {unused[:6]}')
    tracker = ActiveWeightBudgetTracker(model)
    wire.send(control, {'event': 'ready', 'gamma': int(ops.max_proposal_tokens(model)),
                        'target_layer_ids': [int(v) for v in model.target_layer_ids]})
    context = None

    class Sampler:
        def draw(self, q):
            wire.send(control, {'event': 'draw', 'q': q})
            reply = wire.receive(sys.stdin.buffer, device=device)
            if reply.get('event') != 'token':
                raise ValueError('expected harness token')
            return reply['token']

    with torch.inference_mode():
        while True:
            request = wire.receive(sys.stdin.buffer, device=device)
            command = request.pop('command')
            if command == 'stop':
                break
            try:
                if command == 'init':
                    request['initial_output'] = SimpleNamespace(**request['initial_output'])
                    context = tracker.meter_init(lambda: ops.init_context(model, **request))
                    wire.send(control, {'event': 'done', 'budget': tracker.summary()})
                elif command == 'propose':
                    proposal = tracker.meter_propose(lambda: ops.propose(model, context=context, sampler=Sampler(), **request))
                    wire.send(control, {'event': 'proposal',
                                        'draft_token_count': int(proposal.draft_token_count),
                                        'verify_input_ids': proposal.verify_input_ids,
                                        'budget': tracker.summary()})
                elif command == 'update':
                    verification = request['verification']
                    verification['target_output'] = SimpleNamespace(**verification['target_output'])
                    tracker.meter_update(lambda: ops.update(model, context, SimpleNamespace(**verification)))
                    wire.send(control, {'event': 'done', 'budget': tracker.summary()})
                else:
                    raise ValueError('unknown candidate command')
            except ShapeContractError as exc:
                wire.send(control, {'event': 'budget_exceeded', 'detail': str(exc), 'budget': tracker.summary()})
                break


if __name__ == '__main__':
    main()
