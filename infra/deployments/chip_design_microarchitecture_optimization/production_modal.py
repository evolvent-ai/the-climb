"""Task-specific private production VM. No image/resource overrides or development volumes."""
import asyncio
from importlib.metadata import version
import json
import os
import tempfile
from pathlib import Path
import time

import modal
from harbor.environments.modal import ModalEnvironment
from harbor.constants import MAIN_SERVICE_NAME
from harbor.models.trial.paths import EnvironmentPaths
import identity
import policy

HERE=Path(__file__).resolve().parent
REMOTE='/opt/task_grader/noc/production_deployment'
QUALIFY='/opt/task_grader/noc/tests/qualify.py'

class ProductionModalEnvironment(ModalEnvironment):
    def __init__(self,*args,**kwargs):
        if version('harbor')!='0.15.0' or version('modal')!='1.6.1':
            raise ValueError('Requires Harbor 0.15.0 / Modal 1.6.1')
        for name in ('image_id','sandbox_timeout_secs','sandbox_idle_timeout_secs','app_name',
            'registry_secret','volumes','secrets','extra_docker_compose','persistent_env',
            'override_cpus','override_memory_mb','override_gpus','override_tpu','modal_vm_runtime'):
            if kwargs.get(name) not in (None,{},[],False):
                raise ValueError('Production override forbidden: '+name)
        kwargs.update(sandbox_timeout_secs=policy.TTL_SECONDS,modal_vm_runtime=True,
                      app_name='task-noc-production-private',volumes={},secrets=[])
        super().__init__(*args,**kwargs)
        paths=EnvironmentPaths.for_os(self.task_env_config.os)
        expected_mounts=[
            {'type':'bind','source':self.trial_paths.verifier_dir.resolve().absolute().as_posix(),
             'target':str(paths.verifier_dir)},
            {'type':'bind','source':self.trial_paths.agent_dir.resolve().absolute().as_posix(),
             'target':str(paths.agent_dir)},
            {'type':'bind','source':self.trial_paths.host_artifact_path(
                MAIN_SERVICE_NAME,paths.artifacts_dir.as_posix()).resolve().absolute().as_posix(),
             'target':str(paths.artifacts_dir)},
        ]
        if self._mounts!=expected_mounts:
            raise ValueError('Requires exactly the three standard Harbor trial mounts')
        self.task_root=self.environment_dir.parent
        self.lock=identity.load(self.task_root)
        if (self._compose_mode or self.task_env_config.docker_image or self._persistent_env
            or self._effective_cpus!=48 or self._effective_memory_mb!=262144 or self._effective_gpus
            or self._network_disabled or self._network_is_allowlist
            or self.task_env_config.workdir!='/app' or not (self.environment_dir/'Dockerfile').is_file()):
            raise ValueError('Requires direct public-network 48CPU/256GiB VM, /app and retained Dockerfile')
        health=self.task_env_config.healthcheck
        if (health is None or health.command!='/usr/bin/python3 /opt/task_noc/delivery/initialize.py && /usr/local/bin/task_healthcheck.sh'
            or health.timeout_sec!=300 or health.retries!=1):
            raise ValueError('Use reviewed cold initialization healthcheck: 300s / one attempt')
        self.owned_sandbox_id=None
        self.creation_started=None
        self.creation_wall=None
        self.creation_outcome_unknown=False
        self.termination_confirmed=False
        self.qualification=None
        self.terminal_code=None
        self.tags={'purpose':'noc-production','session':self.session_id}

    def _persist(self,phase):
        directory=self.trial_paths.trial_dir
        directory.mkdir(parents=True,exist_ok=True)
        record={'phase':phase,'session_name':self.session_id,'app_name':self._app_name,
            'image_id':self.lock['image_id'],'tags':self.tags,'ttl_seconds':57600,
            'app_id':self._app.app_id if getattr(self,'_app',None) is not None else None,
            'created_monotonic':self.creation_started,'creation_started_wall':self.creation_wall,
            'observed_wall_time':time.time(),
            'owned_sandbox_id':self.owned_sandbox_id,
            'creation_outcome_unknown':self.creation_outcome_unknown,
            'termination_confirmed':self.termination_confirmed,'terminal_code':self.terminal_code,
            'qualification':self.qualification}
        fd,name=tempfile.mkstemp(prefix='.production-environment-',dir=directory)
        with os.fdopen(fd,'w') as output:
            json.dump(record,output,indent=2);output.flush();os.fsync(output.fileno())
        os.replace(name,directory/'production_environment_receipt.json')

    async def start(self,force_build=False):
        if force_build or self.creation_started is not None:
            raise ValueError('No rebuild or repeated creation')
        self.lock=identity.load(self.task_root)
        self.creation_started=time.monotonic()
        self.creation_wall=time.time()
        self._persist('image_lookup_start')
        try:
            self._image=await modal.Image.from_id.aio(self.lock['image_id'])
            self._app=await modal.App.lookup.aio(name=self._app_name,create_if_missing=True)
            self.creation_outcome_unknown=True
            self._persist('create_pending')
            self._sandbox=await modal.Sandbox.create.aio('sh','-c','sleep infinity',image=self._image,
                app=self._app,runtime='vm',cpu=(48,48),memory=(262144,262144),timeout=57600,
                name=self.session_id,block_network=False,volumes={},secrets=[],
                tags=self.tags)
            self.owned_sandbox_id=self._sandbox.object_id
            self.creation_outcome_unknown=False
            self._persist('owned_created')
            made=await self._sdk_exec('mkdir -p /app')
            if made.return_code: raise RuntimeError('Could not create /app')
            await self.ensure_dirs(self._mount_targets(writable_only=True))
            await self._upload_environment_dir_after_start()
            # Exactly inherited Harbor behavior; a later Harbor healthcheck is
            # idempotent and validates the already-frozen acquisition assets.
            await asyncio.wait_for(self.run_healthcheck(),330)
            result=await self.exec('mkdir -p '+REMOTE,user='root',timeout_sec=10)
            if result.return_code: raise RuntimeError('Cannot stage private qualification')
            await self.upload_file(self.task_root/'tests/qualify.py',QUALIFY)
            await self.upload_file(HERE/'approved_lock.json',REMOTE+'/lock.json')
            result=await asyncio.wait_for(self.exec(
                'chmod 400 '+QUALIFY+' '+REMOTE+'/lock.json && /usr/bin/python3 -I '+QUALIFY+' '+REMOTE+'/lock.json',
                user='root',timeout_sec=300),310)
            if result.return_code: raise RuntimeError('Installed source/calibration qualification failed: '+(result.stderr or '')[-2000:])
            self.qualification=json.loads(result.stdout)
            self.check_research_ready()
            self._persist('qualified_before_agent_setup')
        except BaseException as error:
            try:
                self._persist('start_failed_'+type(error).__name__)
            finally:
                if self.owned_sandbox_id is not None:
                    from cleanup import cancellation_safe,stop_owned
                    await cancellation_safe(stop_owned(self))
            # Unknown create has no confirmed cleanup. Preserve session/name/TTL
            # for operator reconciliation; never report it as terminated.
            raise

    def check_research_ready(self):
        if not self.qualification or self.qualification.get('qualified') is not True:
            raise RuntimeError('Production VM has no successful root qualification')
        if time.monotonic()-self.creation_started+50400+120>57600:
            raise RuntimeError('Insufficient remaining VM TTL for research and cleanup')
        if identity.load(self.task_root)!=self.lock:
            raise RuntimeError('Production lock/profile changed after qualification')

    async def stop(self,delete=True):
        if delete is not True: raise ValueError('Owned production VM must be deleted')
        if self._sandbox is None:
            if self.creation_outcome_unknown: raise RuntimeError('Creation outcome unknown; cleanup unconfirmed')
            return
        if self._sandbox.object_id!=self.owned_sandbox_id:
            raise RuntimeError('Refusing termination of a VM not owned by this adapter')
        try:
            self._persist('termination_pending')
        except OSError:
            pass  # A full host log disk must not prevent owned VM termination.
        self.terminal_code=await self._sandbox.terminate.aio(wait=True)
        if type(self.terminal_code) is not int:
            self._persist('termination_unconfirmed')
            raise RuntimeError('Modal did not return a terminal exit code')
        self.termination_confirmed=True
        self._persist('termination_confirmed')
