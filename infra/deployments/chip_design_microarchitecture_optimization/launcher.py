"""Explicit NoC production entry. Default is offline validation; --execute launches."""
import argparse
import asyncio
import hashlib
import importlib.metadata
import json
from pathlib import Path
import tomllib
import guard
from cleanup import cancellation_safe, stop_owned

HERE = Path(__file__).resolve().parent
TASK = HERE.parents[2] / 'tasks/ee/chip_design_microarchitecture_optimization'

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def configure(raw, task, profile):
    raw = dict(raw)
    if profile not in ('terminus', 'native', 'oracle'):
        raise ValueError('Unsupported profile')
    for key in ('timeout_multiplier', 'agent_timeout_multiplier', 'verifier_timeout_multiplier'):
        if raw.get(key) not in (None, 1, 1.0):
            raise ValueError('Timeout multiplier forbidden: ' + key)
        raw[key] = 1.0
    if raw.get('n_attempts', 1) != 1 or raw.get('retry', {}).get('max_retries', 0) != 0:
        raise ValueError('A production research window has no trial retries')
    if raw.get('datasets') or raw.get('plugins') or raw.get('extra_instruction_paths'):
        raise ValueError('Only this local task and its public instruction are allowed')
    if raw.get('tasks') not in (None, []):
        raise ValueError('Task is selected by --task only')
    agents = raw.get('agents', [{}])
    if len(agents) != 1:
        raise ValueError('Exactly one agent required')
    agent = dict(agents[0])
    selected = {'native':'profiles:ProductionSolCodex', 'terminus':'profiles:ProductionTerminus2', 'oracle':'oracle_profile:ProductionOracle'}[profile]
    if agent.get('name') is not None or agent.get('import_path') not in (None, selected):
        raise ValueError('Use the mandatory production budget profile')
    for key in ('override_timeout_sec', 'max_timeout_sec'):
        if agent.get(key) not in (None, 43200):
            raise ValueError('Agent phase must be capped at 43200')
        agent[key] = 43200
    agent['import_path'] = selected
    if profile == 'native':
        if agent.get('model_name', 'gpt-6.1-sol') != 'gpt-6.1-sol':
            raise ValueError('Native profile requires gpt-6.1-sol')
        agent['model_name'] = 'gpt-6.1-sol'
        kwargs = dict(agent.get('kwargs', {}))
        if set(kwargs) - {'version', 'reasoning_effort'}:
            raise ValueError('Native OAuth profile forbids additional agent kwargs')
        extra = dict(agent.get('env', {}))
        if set(extra) - {'CODEX_AUTH_JSON_PATH', 'TASK_AGENT_TIMEOUT_SEC'}:
            raise ValueError('Native OAuth profile forbids provider/config environment overrides')
        if agent.get('skills') or agent.get('mcp_servers'):
            raise ValueError('Native OAuth profile uses only the public task instruction')
        for key, value in {'version': '0.163.0', 'reasoning_effort': 'max'}.items():
            if kwargs.get(key, value) != value:
                raise ValueError('Native profile pin mismatch: ' + key)
            kwargs[key] = value
        agent['kwargs'] = kwargs
    elif profile == 'oracle':
        if agent.get('model_name') is not None or agent.get('kwargs') or agent.get('env'):
            raise ValueError('Oracle uses the task solution, no model/kwargs/env overrides')
        agent['kwargs'] = {'task_dir': str(task.resolve())}
    elif not agent.get('model_name'):
        raise ValueError('Terminus requires explicit model_name')
    verifier = dict(raw.get('verifier', {}))
    if verifier.get('disable', False):
        raise ValueError('Final is mandatory')
    for key in ('override_timeout_sec', 'max_timeout_sec'):
        if verifier.get(key) not in (None, 7200):
            raise ValueError('Final maximum must be 7200')
        verifier[key] = 7200
    definition = tomllib.loads((task / 'task.toml').read_text())
    if definition['agent']['timeout_sec'] != 43200 or definition['verifier']['timeout_sec'] != 7200:
        raise ValueError('Promote task agent=43200 and verifier=7200 first')
    if definition['verifier'].get('environment_mode') != 'shared':
        raise ValueError('Deadline and final require the same owned VM')
    if definition['budgets']['max_tests'] != 10:
        raise ValueError('Expected ten feedback calls and a separate mandatory final')
    if not (task / 'environment/Dockerfile').is_file():
        raise ValueError('Keep Dockerfile to avoid pre-healthcheck /app upload')
    for name in ('environment/_delivery/research_budget.py', 'tests/test.sh'):
        if sha(task / name) != sha(TASK / name):
            raise ValueError('Final deployment entry is not the reviewed patch: ' + name)
    raw.update(agents=[agent], verifier=verifier, tasks=[{'path': str(task)}],
               n_attempts=1, n_concurrent_trials=1, retry={'max_retries': 0})
    if raw.get('environment', {}).get('delete', True) is not True:
        raise ValueError('Owned trial environment must be deleted')
    return raw


async def execute(config):
    from harbor.job import Job
    from harbor.models.job.config import JobConfig
    if importlib.metadata.version('harbor') != '0.15.0':
        raise RuntimeError('Reviewed Harbor version is 0.15.0')
    guard.ACTIVE = guard.Guard()
    instance = await Job.create(JobConfig.model_validate(config))
    job = asyncio.create_task(instance.run())
    deadline = asyncio.create_task(guard.ACTIVE.expired())
    completed = False
    try:
        done, _ = await asyncio.wait((job, deadline), return_when=asyncio.FIRST_COMPLETED)
        if job in done and deadline not in done:
            result = await job
            completed = True
            return result
        raise TimeoutError('Agent plus final 50400-second window expired; final incomplete')
    finally:
        deadline.cancel()
        if not completed:
            job.cancel()
            if guard.ACTIVE.environment is not None:
                await cancellation_safe(stop_owned(guard.ACTIVE.environment))
            try:
                await asyncio.wait_for(job, 120)
            except (Exception, asyncio.CancelledError):
                pass
        await asyncio.gather(deadline, return_exceptions=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', required=True, type=Path)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--profile', choices=('terminus', 'native', 'oracle'), default='terminus')
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    config = configure(json.loads(args.config.read_text()), args.task.resolve(), args.profile)
    if not args.execute:
        print(json.dumps({'validated': True, 'profile': args.profile, 'agent_sec': 43200,
                          'total_sec': 50400, 'final_max_sec': 7200}))
        return
    asyncio.run(execute(config))

if __name__ == '__main__':
    main()
