"""Mandatory production environment + budget launcher; offline unless --execute."""
import argparse
import asyncio
import json
from pathlib import Path
import sys
import identity


def prepare(task, raw):
    lock=identity.load(task)
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    from launcher import configure
    config=configure(raw,task,lock['agent_profile'])
    environment=dict(config.get('environment',{}))
    if environment.get('type') is not None or environment.get('import_path') not in (None,'production_modal:ProductionModalEnvironment'):
        raise ValueError('Use the mandatory production environment')
    for name in ('kwargs','env','mounts','extra_docker_compose','override_cpus','override_memory_mb',
                 'override_storage_mb','override_gpus','override_tpu','force_build'):
        if environment.get(name) not in (None,{},[],False):
            raise ValueError('Production environment override forbidden: '+name)
    environment.update(import_path='production_modal:ProductionModalEnvironment',delete=True)
    config['environment']=environment
    # Bounded setup fits the 2h setup/cleanup TTL reserve; a final readiness check
    # inside the agent budget boundary rejects a VM whose reserve was exhausted.
    agent=config['agents'][0]
    if agent.get('override_setup_timeout_sec') not in (None,3600):
        raise ValueError('Production setup timeout is 3600')
    agent['override_setup_timeout_sec']=3600
    config['agent_setup_timeout_multiplier']=1.0
    return config,lock


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--task',required=True,type=Path)
    p.add_argument('--config',required=True,type=Path)
    p.add_argument('--execute',action='store_true')
    args=p.parse_args()
    config,lock=prepare(args.task.resolve(),json.loads(args.config.read_text()))
    if not args.execute:
        print(json.dumps({'validated':True,'profile':lock['agent_profile'],
            'resources':lock['resources'],'cloud_started':False}))
        return
    from launcher import execute
    asyncio.run(execute(config))

if __name__=='__main__': main()
