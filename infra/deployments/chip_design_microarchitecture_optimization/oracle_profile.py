"""Explicit Harbor oracle lifecycle: original OracleAgent, real supervised solve."""
from pathlib import Path
import shlex
from harbor.agents.oracle import OracleAgent
from harbor.agents.installed.base import NonZeroAgentExitCodeError
from harbor.models.trial.paths import EnvironmentPaths, TrialPaths
from harbor.utils.scripts import build_execution_command
from profiles import BudgetProfile, PREFIX, root


class _SolveEnvironment:
    """Delegate all original operations; supervise only the exact solve command."""
    def __init__(self, environment, expected):
        self.environment = environment
        self.expected = expected
        self.solve_exit = None
        self.solve_started = False

    def __getattr__(self, name):
        return getattr(self.environment, name)

    async def exec(self, command, **kwargs):
        if command == self.expected:
            if self.solve_started:
                raise RuntimeError('Oracle solve cannot restart within its window')
            self.solve_started = True
            command = PREFIX + ' agent -- /bin/bash -c ' + shlex.quote(command)
            kwargs['user'] = 'root'
            result = await self.environment.exec(command=command, **kwargs)
            self.solve_exit = result.return_code
            return result
        return await self.environment.exec(command=command, **kwargs)


class _SupervisedOracle(OracleAgent):
    def __init__(self, logs_dir, task_dir, **kwargs):
        # Harbor only auto-injects these arguments for name=oracle, not import_path.
        # The reviewed launcher supplies task_dir; Harbor's actual logs_dir binds trial.
        logs_dir = Path(logs_dir)
        paths = TrialPaths(trial_dir=logs_dir.parent)
        if paths.agent_dir != logs_dir:
            raise ValueError('Expected original single-step Harbor agent log directory')
        if kwargs.get('model_name') is not None:
            raise ValueError('Oracle never selects a model')
        super().__init__(logs_dir=logs_dir, task_dir=Path(task_dir), trial_paths=paths,
                         agent_timeout_sec=43200, **kwargs)
        if self._task.has_steps or self._task.config.solution.env:
            raise ValueError('Reviewed oracle is single-step with unchanged solution environment')

    async def run(self, instruction, environment, context):
        paths = EnvironmentPaths.for_os(environment.os)
        solution_dir, solve_path = self._resolve_solution_paths()
        expected = build_execution_command(
            str(paths.solution_dir / solve_path.relative_to(solution_dir).as_posix()),
            stdout_path=str(paths.agent_dir / self._ORACLE_LOG_FILE),
            task_os=self._task.config.environment.os)
        proxy = _SolveEnvironment(environment, expected)
        await super().run(instruction, proxy, context)
        if not proxy.solve_started or proxy.solve_exit is None:
            raise RuntimeError('Original OracleAgent did not complete its supervised solve')
        if proxy.solve_exit != 0:
            # Preserve actual installer failure as a Harbor exception, after original
            # OracleAgent writes exit-code.txt. BudgetProfile confirms terminal first.
            raise NonZeroAgentExitCodeError('Oracle solve exited '+str(proxy.solve_exit))


class ProductionOracle(BudgetProfile, _SupervisedOracle):
    profile = 'oracle'

    async def confirm_terminal(self, environment):
        await root(environment, 'terminal')
        return True
