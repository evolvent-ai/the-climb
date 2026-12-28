"""Run a focused, probe-only router elaboration on a frozen stage bundle."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
from pathlib import Path
import shutil

from . import physical_execution, simulation_execution
from implementation_config import ImplementationConfig
from process_runner import run_shared
from .router_contract import (Elaboration, TYPE_PARAMETERS, VALUE_PARAMETERS,
                             compare_signatures, verify_payload_and_collectives)
from network_context import validate_descriptor


def digest(path: Path) -> str:
    return simulation_execution.digest(path)


def manifest(root: Path) -> dict:
    result = {}
    for path in sorted(root.rglob('*')):
        if path.is_symlink():
            raise ValueError('Audit inputs cannot contain symlinks')
        if path.is_file():
            result[str(path.relative_to(root))] = digest(path)
    return result


def tool_manifest(root: Path) -> dict:
    """Hash the installed tool by logical file path and dereferenced content.

    Installation symlinks are normalized by copytree(symlinks=False), matching
    simulation bundle capture. Audit inputs themselves must contain no symlinks.
    """
    result = {}
    for parent, directories, files in os.walk(root, followlinks=True):
        current = Path(parent)
        ancestors = {p.resolve() for p in (current, *current.parents)}
        for name in directories:
            child = current / name
            if child.resolve() in ancestors:
                raise ValueError('Cyclic tool installation symlink')
        for name in files:
            path = current / name
            result[str(path.relative_to(root))] = digest(path)
    if not result:
        raise ValueError('Missing pinned Verilator installation')
    return dict(sorted(result.items()))


# This locked dependency's deprecated transistor model is outside the original
# system graph and not parseable by pinned Verilator. Never filter by basename.
UNUSED_ANALOG_SUFFIX = '/tech_cells_generic-ca7afcf573273d1f/src/deprecated/pad_functional.sv'


def excluded_analog_sources(stage: str, bundle: Path) -> list[dict]:
    if stage != 'physical':
        return []
    lines = [line.removeprefix('export VERILOG_FILES = ').split()
             for line in (bundle / 'config.mk').read_text().splitlines()
             if line.startswith('export VERILOG_FILES = ')]
    if len(lines) != 1:
        raise ValueError('Expected one frozen physical source list')
    return [dict(path=name, sha256=digest(Path(name)),
                 reason='Locked unused deprecated analog pad model; pinned Verilator rejects rpmos')
            for name in lines[0] if name.endswith(UNUSED_ANALOG_SUFFIX)]


def source_arguments(stage: str, bundle: Path, record: dict) -> list[str]:
    """Retain stage source/preprocessor inputs, replacing only build/top modes."""
    if stage == 'system':
        includes = [v for v in record['command'] if v.startswith('-I')]
        return ['--assert', '--timing', '--timescale', '1ns/1ps',
                *includes, '-f', str(bundle / 'sources.f')]
    if stage != 'physical':
        raise ValueError('Expected system or physical stage')
    variables = {}
    for line in (bundle / 'config.mk').read_text().splitlines():
        if line.startswith('export '):
            key, value = line.removeprefix('export ').split(' = ', 1)
            variables[key] = value
    sources = [name for name in variables['VERILOG_FILES'].split()
               if not name.endswith(UNUSED_ANALOG_SUFFIX)]
    includes = ['-I' + p for p in variables['VERILOG_INCLUDE_DIRS'].split()]
    defines = variables['VERILOG_DEFINES'].split()
    if any(re.fullmatch(r'-D[A-Za-z_][A-Za-z0-9_]*(?:=[^\s]+)?', item) is None
           for item in defines):
        raise ValueError('Invalid frozen physical preprocessor definition')
    return ['--timing', *includes, *defines, *sources]


PAYLOAD = r'''
import json, subprocess, sys
from pathlib import Path
command = json.loads(Path(sys.argv[1]).read_text())
with Path('/output/elaboration.log').open('w') as log:
    result = subprocess.run(command, cwd='/output', stdout=log, stderr=subprocess.STDOUT)
Path('/output/elaboration.json').write_text(json.dumps({'exit_code': result.returncode}))
sys.exit(result.returncode)
'''


def build(stage: str, bundle: Path, run: Path, *, timeout: float,
          verilator_root: Path | None = None) -> dict:
    """Return ok=false on failed/partial execution; never publish a partial contract.

    Both bundle and its sibling audit-input directory must be under /models,
    which the shared executor exposes read-only. The ordinary bundle is untouched.
    """
    if stage not in {'system', 'physical'} or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError('Expected a stage and finite positive timeout')
    bundle = bundle.resolve()
    if not bundle.is_relative_to('/models'):
        raise ValueError('The immutable stage bundle must be below /models')
    verify = simulation_execution.verify_bundle if stage == 'system' else physical_execution.verify_bundle
    record = verify(bundle)
    before = digest(bundle / 'bundle.json')
    audit = bundle.with_name(bundle.name + '_router_contract')
    audit.mkdir(exist_ok=False)
    tool = bundle / 'verilator' if stage == 'system' else verilator_root
    if tool is None:
        raise ValueError('Physical elaboration requires the pinned Verilator root')
    tool_before = tool_manifest(tool)
    shutil.copytree(tool, audit / 'verilator', symlinks=False)
    if manifest(audit / 'verilator') != tool_before or tool_manifest(tool) != tool_before:
        raise ValueError('Pinned elaboration tool changed during capture')
    witness = Path(__file__).resolve().parents[1] / '_handout/router_contract_witness.sv'
    witness_before = digest(witness)
    shutil.copyfile(witness, audit / 'witness.sv')
    if digest(witness) != witness_before or digest(audit / 'witness.sv') != witness_before:
        raise ValueError('Trusted witness changed during capture')
    excluded_sources = excluded_analog_sources(stage, bundle)
    top = 'cluster_tile' if stage == 'system' else 'floo_synth_nw_2tiles'
    command = [str(audit / 'verilator/bin/verilator'), '--json-only', '--no-json-edit-nums',
               '--json-only-output', '/output/router.tree.json', '--Mdir', '/output/obj',
               '-Wno-fatal', '-Wno-ENUMVALUE', '--top-module', top,
               *source_arguments(stage, bundle, record), str(audit / 'witness.sv')]
    (audit / 'command.json').write_text(json.dumps(command))
    audit_before = manifest(audit)
    for path in audit.rglob('*'):
        path.chmod(0o555 if path.is_dir() or os.access(path, os.X_OK) else 0o444)
    audit.chmod(0o555)
    run.mkdir(parents=True, exist_ok=False)
    driver, output = run / 'driver', run / 'output'
    driver.mkdir()
    output.mkdir()
    (driver / 'elaborate.py').write_text(PAYLOAD)
    (driver / 'elaborate.py').chmod(0o444)
    driver.chmod(0o555)
    supervised = run_shared(
        ['/usr/bin/python3', '-I', str(driver / 'elaborate.py'), str(audit / 'command.json')],
        run / 'process', artifact_dir=driver, exchange_dir=output,
        venv_dir=Path('/OpenROAD-flow-scripts'),
        env={'PATH': '/usr/bin:/bin', 'LC_ALL': 'C.UTF-8',
             'VERILATOR_ROOT': str(audit / 'verilator/share/verilator')}, timeout=timeout)
    verify(bundle)
    if digest(bundle / 'bundle.json') != before or manifest(audit) != audit_before:
        raise ValueError('Elaboration inputs changed during execution')
    result = dict(ok=False, stage=stage, supervision=supervised, bundle_sha256=before,
                  command=command, excluded_sources=excluded_sources,
                  witness_sha256=witness_before, tool_files=tool_before,
                  audit_inputs=audit_before, adapter_sha256=digest(Path(__file__)),
                  signature_reader_sha256=digest(Path(__file__).with_name('router_contract.py')),
                  supervisor_sha256=digest(Path(__file__).resolve().parents[2] / 'environment/build/process_runner.py'),
                  shared_executor_sha256=digest(Path(os.environ.get('TASK_INFRA_DIR', '/opt/task_infra')) / 'candidate_exec.py'))
    if completed(supervised):
        try:
            status = json.loads((output / 'elaboration.json').read_text())
            if type(status.get('exit_code')) is not int or status['exit_code'] != 0:
                raise ValueError('Elaboration did not complete successfully')
            tree = Elaboration.read(output / 'router.tree.json')
            parent = tree.module(top)
            names = ['i_router'] if stage == 'system' else ['i_floo_nw_router0', 'i_floo_nw_router1']
            signatures = [tree.signature(tree.instance(parent, name)) for name in names]
            descriptor = record['network_context']
            config = ImplementationConfig(**descriptor['implementation_config'])
            contract = compare_signatures(signatures[0], signatures if stage == 'physical'
                                          else [signatures[0], signatures[0]], config)
            verify_payload_and_collectives(signatures[0], descriptor['payload_bits'])
            contract.update(stage=stage, observed_instances=len(names), network_context=descriptor,
                            excluded_sources=excluded_sources,
                            bundle_sha256=before, witness_sha256=witness_before,
                            tool_manifest_sha256=hashlib.sha256(json.dumps(tool_before, sort_keys=True).encode()).hexdigest(),
                            elaboration_sha256=digest(output / 'router.tree.json'))
            contract.pop('physical_instances')
            result.update(ok=True, contract=contract)
        except (ValueError, KeyError, TypeError, OSError) as error:
            result['error'] = f'{type(error).__name__}: {error}'
    (run / 'receipt.json').write_text(json.dumps(result, indent=2) + '\n')
    return result


def completed(supervised: dict) -> bool:
    return (type(supervised.get('exit_code')) is int and supervised['exit_code'] == 0
            and supervised.get('timed_out') is False
            and supervised.get('cancelled') is False and 'error' not in supervised)


def validate_contract(receipt: dict, stage: str) -> dict:
    """Validate one trusted stage receipt, including standalone system success."""
    count = {'system': 1, 'physical': 2}.get(stage)
    if count is None or receipt.get('ok') is not True or receipt.get('stage') != stage:
        raise ValueError(f'Missing successful {stage} router elaboration')
    contract = receipt.get('contract')
    if not isinstance(contract, dict) or contract.get('stage') != stage:
        raise ValueError('Missing stage contract')
    if type(contract.get('observed_instances')) is not int or contract['observed_instances'] != count:
        raise ValueError('Wrong router witness instance count')
    for key in ('signature_sha256', 'bundle_sha256', 'witness_sha256',
                'tool_manifest_sha256', 'elaboration_sha256'):
        if not isinstance(contract.get(key), str) or re.fullmatch(r'[0-9a-f]{64}', contract[key]) is None:
            raise ValueError(f'Missing contract provenance: {key}')
    descriptor = validate_descriptor(contract.get('network_context'))
    parameters = contract.get('parameters')
    if not isinstance(parameters, dict) or parameters.keys() != VALUE_PARAMETERS | TYPE_PARAMETERS:
        raise ValueError('Incomplete contract parameters')
    for name, parameter in parameters.items():
        expected = {'dtype', 'value'} if name in VALUE_PARAMETERS else {'dtype'}
        if not isinstance(parameter, dict) or parameter.keys() != expected or not isinstance(parameter['dtype'], dict):
            raise ValueError(f'Invalid parameter record: {name}')
        if name in VALUE_PARAMETERS and type(parameter['value']) is not int:
            raise ValueError(f'Invalid parameter value: {name}')
    config = ImplementationConfig(**descriptor['implementation_config'])
    signature = compare_signatures(parameters, [parameters, parameters], config)
    verify_payload_and_collectives(parameters, descriptor['payload_bits'])
    if signature['signature_sha256'] != contract['signature_sha256']:
        raise ValueError('Contract signature digest mismatch')
    return contract


def compare_contracts(system: dict, physical: dict) -> None:
    """Require successful stage receipts from the trusted controller."""
    left, right = validate_contract(system, 'system'), validate_contract(physical, 'physical')
    for key in ('network_context', 'parameters', 'signature_sha256', 'witness_sha256', 'tool_manifest_sha256'):
        if left[key] != right[key]:
            raise ValueError(f'Cross-stage router contract mismatch: {key}')


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('system', 'physical'), required=True)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--timeout', type=float, required=True)
    parser.add_argument('--verilator-root', type=Path)
    args = parser.parse_args()
    result = build(args.stage, args.bundle, args.run, timeout=args.timeout,
                   verilator_root=args.verilator_root)
    print(json.dumps(result, sort_keys=True))
    raise SystemExit(0 if result['ok'] else 1)


if __name__ == '__main__':
    main()
