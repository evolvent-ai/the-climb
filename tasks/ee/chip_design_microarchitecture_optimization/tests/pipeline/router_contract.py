"""Fail-closed structural signatures from pinned Verilator elaboration JSON.

This checks a router specialization, not equivalence of its traffic environment
or synthesis/simulation frontend semantics. Callers must bind input manifests
and generated package hashes to the same captured implementation.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from implementation_config import ImplementationConfig

VALUE_PARAMETERS = frozenset('AxiCfgN AxiCfgW RouteAlgo NumRoutes NumInputs NumOutputs '
    'InFifoDepth OutFifoDepth XYRouteOpt NoLoopback WideRwDecouple VcImpl '
    'CollectiveCfg NumAddrRules'.split())
TYPE_PARAMETERS = frozenset('id_t hdr_t addr_rule_t floo_req_t floo_rsp_t floo_wide_t '
    'red_wide_req_t red_wide_rsp_t red_narrow_req_t red_narrow_rsp_t'.split())


def constant(node: dict) -> int:
    if node.get('type') != 'CONST':
        raise ValueError('Expected elaborated constant')
    match = re.fullmatch(r"\d+'s?([hbd])([0-9a-fA-F_]+)", node['name'])
    if not match:
        raise ValueError(f"Unsupported/unknown constant: {node['name']}")
    return int(match[2].replace('_', ''), {'h': 16, 'b': 2, 'd': 10}[match[1]])


class Elaboration:
    def __init__(self, tree: dict):
        self.nodes = {}
        self._index(tree)

    @classmethod
    def read(cls, path: Path) -> Elaboration:
        return cls(json.loads(path.read_text()))

    def _index(self, value):
        if isinstance(value, dict):
            if 'addr' in value:
                if value['addr'] in self.nodes:
                    raise ValueError('Duplicate elaboration node address')
                self.nodes[value['addr']] = value
            for child in value.values():
                self._index(child)
        elif isinstance(value, list):
            for child in value:
                self._index(child)

    def ref(self, address: str) -> dict:
        if address not in self.nodes:
            raise ValueError(f'Missing elaboration reference: {address}')
        return self.nodes[address]

    def module(self, original_name: str) -> dict:
        found = [n for n in self.nodes.values() if n.get('type') == 'MODULE'
                 and n.get('origName', n.get('name')) == original_name]
        if len(found) != 1:
            raise ValueError(f'Expected one elaborated module {original_name}, got {len(found)}')
        return found[0]

    def instance(self, parent: dict, name: str, expected_module='floo_nw_router') -> dict:
        cells = [n for n in parent['stmtsp'] if n.get('type') == 'CELL'
                 and n.get('origName', n.get('name')) == name]
        if len(cells) != 1:
            raise ValueError(f'Expected one direct cell {name}')
        result = self.ref(cells[0]['modp'])
        if result.get('origName') != expected_module:
            raise ValueError(f'{name} does not elaborate {expected_module}')
        return result

    def dtype(self, address: str, active=()) -> dict:
        if address in active:
            raise ValueError('Recursive/unsupported router type')
        n = self.ref(address)
        kind = n['type']
        active = (*active, address)
        def subtype():
            pointer = n.get('refDTypep') or n.get('dtypep')
            if pointer == address:
                raise ValueError(f'Missing resolved subtype: {kind}')
            return self.dtype(pointer, active)
        if kind in {'REFDTYPE', 'PARAMTYPEDTYPE'}:
            return subtype()
        if kind == 'BASICDTYPE':
            if n.get('rangep'):
                raise ValueError('Unresolved basic type range')
            return dict(kind=kind, keyword=n['keyword'], range=n.get('range'),
                        signed=n.get('signed', False))
        if kind in {'PACKARRAYDTYPE', 'UNPACKARRAYDTYPE'}:
            return dict(kind=kind, range=n['declRange'], element=subtype())
        if kind in {'STRUCTDTYPE', 'UNIONDTYPE'}:
            members = []
            for member in n['membersp']:
                if member['type'] != 'MEMBERDTYPE':
                    raise ValueError('Unknown struct member')
                members.append(dict(name=member['name'], lsb=int(member.get('lsb', 0)),
                                    dtype=self.dtype(member['refDTypep'], active)))
            if not members:
                raise ValueError('Missing struct members')
            return dict(kind=kind, packed=n.get('packed', False),
                        signed=n.get('signed', False), members=members)
        if kind == 'ENUMDTYPE':
            return dict(kind=kind, base=subtype(), items=[
                dict(name=item['name'], value=constant(item['valuep'][0]))
                for item in n['itemsp']])
        raise ValueError(f'Unsupported elaborated router type: {kind}')

    def signature(self, module: dict) -> dict:
        """Extract the trusted bound witness; ordinary JSON drops unused types."""
        witness = self.instance(module, 'task_contract_witness', 'task_router_contract_witness')
        parameters = {}
        for n in witness['stmtsp']:
            name = n.get('origName', n['name'])
            if n.get('varType') == 'GPARAM':
                if name not in VALUE_PARAMETERS or n['type'] != 'VAR':
                    raise ValueError(f'Unknown witness parameter: {name}')
                if len(n['valuep']) != 1:
                    raise ValueError(f'Unresolved parameter: {name}')
                if name in parameters:
                    raise ValueError(f'Duplicate parameter: {name}')
                parameters[name] = dict(value=constant(n['valuep'][0]),
                                        dtype=self.dtype(n['dtypep']))
            elif n.get('direction') == 'INPUT':
                parameter = name.removeprefix('probe_')
                if parameter not in TYPE_PARAMETERS or parameter in parameters:
                    raise ValueError(f'Unknown or duplicate witness type port: {name}')
                parameters[parameter] = dict(dtype=self.dtype(n['dtypep']))
        if parameters.keys() != VALUE_PARAMETERS | TYPE_PARAMETERS:
            missing = (VALUE_PARAMETERS | TYPE_PARAMETERS) - parameters.keys()
            raise ValueError(f'Missing router parameters: {sorted(missing)}')
        # Read value parameter types from the actual router as well: the fixed
        # witness declaration must not hide an unexpected conversion/truncation.
        actual = {}
        for n in module['stmtsp']:
            if n.get('varType') != 'GPARAM':
                continue
            name = n.get('origName', n['name'])
            if n['type'] != 'VAR' or name not in VALUE_PARAMETERS or name in actual:
                raise ValueError(f'Unexpected actual router parameter: {name}')
            if len(n['valuep']) != 1:
                raise ValueError(f'Unresolved actual router parameter: {name}')
            actual[name] = dict(value=constant(n['valuep'][0]), dtype=self.dtype(n['dtypep']))
            if actual[name] != parameters[name]:
                raise ValueError(f'Witness parameter conversion: {name}')
        if actual.keys() != VALUE_PARAMETERS:
            raise ValueError('Missing actual router value parameters')
        return parameters


CLUSTER_COLLECTIVE_OP_CFG = {
    'EnNarrowMulticast': 1,
    'EnWideMulticast': 1,
    'EnLsbAnd': 1,
    'EnFpAdd': 0,
    'EnFpMul': 0,
    'EnFpMin': 0,
    'EnFpMax': 0,
    'EnIntAdd': 0,
    'EnIntMul': 0,
    'EnIntMinS': 0,
    'EnIntMinU': 0,
    'EnIntMaxS': 0,
    'EnIntMaxU': 0,
}


def compare_signatures(system: dict, physical: list[dict], config: ImplementationConfig) -> dict:
    if len(physical) != 2 or any(item != system for item in physical):
        raise ValueError('Physical two-router specialization differs from system cluster_tile.i_router')
    expected = dict(RouteAlgo=2, NumRoutes=5, NumInputs=5, NumOutputs=5, NumAddrRules=0,
                    XYRouteOpt=1, NoLoopback=0, InFifoDepth=config.in_fifo_depth,
                    OutFifoDepth=config.out_fifo_depth,
                    WideRwDecouple={'None': 0, 'Vc': 1, 'Phys': 2}[config.wide_rw_decouple],
                    VcImpl={'VcNaive': 0, 'VcCredit': 1, 'VcPreemptValid': 2}[config.vc_impl])
    for name, value in expected.items():
        if system[name]['value'] != value:
            raise ValueError(f'Router parameter violates cluster_tile contract: {name}')
    logic = dict(kind='BASICDTYPE', keyword='logic', range=None, signed=False)
    for name in {'addr_rule_t', 'red_narrow_req_t', 'red_narrow_rsp_t'}:
        if system[name]['dtype'] != logic:
            raise ValueError(f'Expected scalar logic default: {name}')
    for name in {'red_wide_req_t', 'red_wide_rsp_t'}:
        dtype = system[name]['dtype']
        if dtype.get('kind') != 'STRUCTDTYPE' or not dtype.get('packed'):
            raise ValueError(f'Expected packed struct matching cluster_tile: {name}')
    digest = hashlib.sha256(json.dumps(system, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    return dict(schema=1, signature_sha256=digest, parameters=system,
                physical_instances=2, scope='elaborated router specialization')


def bit_width(dtype: dict) -> int:
    kind = dtype['kind']
    if kind == 'BASICDTYPE':
        bounds = dtype['range']
        if bounds is not None:
            left, right = map(int, bounds.split(':'))
            return abs(left - right) + 1
        try:
            return {'logic': 1, 'bit': 1, 'byte': 8, 'shortint': 16,
                    'int': 32, 'integer': 32, 'longint': 64, 'time': 64}[dtype['keyword']]
        except KeyError as exc:
            raise ValueError('Unsupported basic width') from exc
    if kind == 'ENUMDTYPE':
        return bit_width(dtype['base'])
    if kind == 'STRUCTDTYPE' and dtype['packed']:
        return sum(bit_width(m['dtype']) for m in dtype['members'])
    if kind == 'UNIONDTYPE' and dtype['packed']:
        return max(bit_width(m['dtype']) for m in dtype['members'])
    if kind == 'PACKARRAYDTYPE':
        left, right = map(int, dtype['range'].strip('[]').split(':'))
        return (abs(left - right) + 1) * bit_width(dtype['element'])
    raise ValueError(f'Unsupported packed width: {kind}')


def struct_field(parameter: dict, name: str) -> dict:
    dtype = parameter['dtype']
    if dtype['kind'] != 'STRUCTDTYPE' or not dtype['packed']:
        raise ValueError('Expected packed configuration struct')
    members = [m for m in dtype['members'] if m['name'] == name]
    if len(members) != 1:
        raise ValueError(f'Missing configuration member: {name}')
    member = members[0]
    return dict(dtype=member['dtype'], value=(parameter['value'] >> member['lsb'])
                & ((1 << bit_width(member['dtype'])) - 1))


def verify_payload_and_collectives(signature: dict, payload_bits: int) -> None:
    if payload_bits not in (128, 256, 512):
        raise ValueError('Unsupported fixed payload width')
    for name, width in (('AxiCfgN', 64), ('AxiCfgW', payload_bits)):
        if struct_field(signature[name], 'DataWidth')['value'] != width:
            raise ValueError(f'Unexpected {name} payload width')
    collective = signature['CollectiveCfg']
    op_cfg = struct_field(collective, 'OpCfg')
    if op_cfg['value'] == 0:
        raise ValueError('cluster_tile collective operations must be enabled')
    for field, expected_value in CLUSTER_COLLECTIVE_OP_CFG.items():
        if struct_field(op_cfg, field)['value'] != expected_value:
            raise ValueError(f'CollectiveCfg.OpCfg.{field} differs from cluster_tile RouteCfg')
    for name in ('NarrRedCfg', 'WideRedCfg'):
        reduction = struct_field(collective, name)
        if (struct_field(reduction, 'RdPipelineDepth')['value'] != 5
                or struct_field(reduction, 'CutOffloadIntf')['value'] != 1):
            raise ValueError('Reduction defaults differ from pinned CollectiveDefaultCfg')


def compare_elaborations(system_path: Path, physical_path: Path,
                         config: ImplementationConfig, payload_bits: int,
                         physical_instances: tuple[str, str]) -> dict:
    """Read focused cluster_tile and physical-top elaborations made from bound inputs."""
    system = Elaboration.read(system_path)
    physical = Elaboration.read(physical_path)
    reference = system.signature(system.instance(system.module('cluster_tile'), 'i_router'))
    top = physical.module('floo_synth_nw_2tiles')
    candidates = [physical.signature(physical.instance(top, name)) for name in physical_instances]
    result = compare_signatures(reference, candidates, config)
    verify_payload_and_collectives(reference, payload_bits)
    result['elaboration_sha256'] = {
        'system': hashlib.sha256(system_path.read_bytes()).hexdigest(),
        'physical': hashlib.sha256(physical_path.read_bytes()).hexdigest(),
    }
    return result


def main() -> None:
    import argparse
    from network_context import verify_context

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--system-json', type=Path, required=True)
    parser.add_argument('--physical-json', type=Path, required=True)
    parser.add_argument('--network-context', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    descriptor = verify_context(args.network_context)
    result = compare_elaborations(args.system_json, args.physical_json,
        ImplementationConfig(**descriptor['implementation_config']), descriptor['payload_bits'],
        ('i_floo_nw_router0', 'i_floo_nw_router1'))
    result['network_context'] = descriptor
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')


if __name__ == '__main__':
    main()
