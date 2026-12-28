"""Mandatory NoC production profiles; original agent loops and jail stay intact."""
import asyncio
import shlex
import hashlib
import time
from pathlib import Path
import guard
from climb_bench.harness import JailedTerminus2, JAIL_WRAPPER
from harbor.agents.installed.base import NonZeroAgentExitCodeError
from harbor.trial.errors import AgentTimeoutError
from native_adapter import OAuthSolCodex
from cleanup import cancellation_safe, finish, stop_owned

TASK = Path(__file__).resolve().parents[3] / 'tasks/ee/chip_design_microarchitecture_optimization'
REMOTE = '/opt/task_grader/noc/tests/research_budget.py'
PREFIX = '/usr/bin/python3 -I ' + REMOTE

async def root(environment, suffix):
    result = await asyncio.wait_for(environment.exec(
        command=PREFIX + ' ' + suffix, user='root', timeout_sec=10), 10)
    if result.return_code != 0:
        raise RuntimeError('Production budget operation failed: ' + suffix.split()[0])
    return result

class BudgetProfile:
    def __init__(self, *args, **kwargs):
        extra = dict(kwargs.get('extra_env') or {})
        if extra.get('TASK_AGENT_TIMEOUT_SEC', '43200') != '43200':
            raise ValueError('Production agent cap must be 43200')
        extra['TASK_AGENT_TIMEOUT_SEC'] = '43200'
        kwargs['extra_env'] = extra
        super().__init__(*args, **kwargs)

    async def run(self, instruction, environment, context):
        known = False
        self._terminal_confirmed = False
        try:
            if guard.ACTIVE is None:
                raise RuntimeError('Use the mandatory production launcher')
            guard.ACTIVE.begin(environment)
            readiness=getattr(environment, 'check_research_ready', None)
            if readiness is not None:
                readiness()
            if environment.default_user not in (None, 'root', 0, '0'):
                raise RuntimeError('Reviewed profiles require root outside the jail')
            expected = hashlib.sha256((TASK / 'environment/_delivery/research_budget.py').read_bytes()).hexdigest()
            check = await asyncio.wait_for(environment.exec(command='sha256sum ' + REMOTE, user='root', timeout_sec=10), 10)
            if check.return_code != 0 or check.stdout.split()[0] != expected:
                raise RuntimeError('Installed production budget helper mismatch')
            await root(environment, 'start')
            try:
                # Body 43100; transport/termination 40; drain 40; slack 20.
                # Harbor's phase guard remains 43200. Cancellation of that guard
                # is unknown and stops the VM, never silently grants admission.
                async with asyncio.timeout(43060 if self.profile == 'terminus' else 43140):
                    if self.profile == 'terminus':
                        await JailedTerminus2.setup(self, environment)
                    await super().run(instruction, environment, context)
            except (AgentTimeoutError, NonZeroAgentExitCodeError):
                # Exception class alone is NOT terminal evidence.
                known = await self.confirm_terminal(environment)
                if not known:
                    raise RuntimeError('Agent error without confirmed terminal state')
                raise
            except TimeoutError:
                # Only Terminus uses host body timeout; its original finally
                # must confirm pane termination before this is eligible.
                known = self.profile == 'terminus' and await self.confirm_terminal(environment)
                if not known:
                    raise RuntimeError('Host timeout with unknown remote execution')
                raise AgentTimeoutError('Production agent body deadline')
            else:
                known = await self.confirm_terminal(environment)
        finally:
            await cancellation_safe(
                finish(environment, known, lambda: root(environment, 'admit ' + self.profile)),
                on_cancel=lambda: stop_owned(environment))

class ProductionSolCodex(BudgetProfile, OAuthSolCodex):
    profile = 'native'

    async def _exec(self, environment, command, user=None, env=None, cwd=None, timeout_sec=None):
        if self._jail_wrapper and JAIL_WRAPPER in command:
            # Called AFTER native stdin transport and unchanged Harbor jail/resume
            # rewriting. The supervisor remains outside the candidate namespace.
            command = PREFIX + ' agent -- /bin/bash -c ' + shlex.quote(command)
            user = 'root'
        return await super()._exec(environment, command, user=user, env=env,
                                   cwd=cwd, timeout_sec=timeout_sec)

    async def confirm_terminal(self, environment):
        await root(environment, 'terminal')
        return True

class ProductionTerminus2(BudgetProfile, JailedTerminus2):
    profile = 'terminus'

    async def setup(self, environment):
        # Harbor 0.15 setup does only wrapper validation + pane start. Defer those
        # unchanged operations until actual run; all constructor fields remain.
        if self._session is not None:
            raise RuntimeError('Unexpected pre-existing Terminus session')

    async def _stop_session(self):
        had_session = self._session is not None
        result = await super()._stop_session()
        self._terminal_confirmed = had_session
        return result

    async def run(self, instruction, environment, context):
        return await super().run(instruction, environment, context)

    async def confirm_terminal(self, environment):
        if not self._terminal_confirmed:
            return False
        deadline = time.monotonic() + 15
        while (remaining := deadline - time.monotonic()) > 0:
            try:
                await asyncio.wait_for(root(environment, 'terminal'), remaining)
                return True
            except (RuntimeError, TimeoutError):
                await asyncio.sleep(min(0.1, max(0, deadline - time.monotonic())))
        return False

    def _new_session(self, environment):
        session = super()._new_session(environment)
        # A kernel-backed remote body guard also covers a disconnected host.
        # Namespace init receives SIGKILL; descendants cannot survive it.
        session._jail_wrapper = PREFIX + ' agent -- ' + JAIL_WRAPPER
        return session
