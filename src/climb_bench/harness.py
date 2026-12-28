"""Jailed harbor agent classes for co-resident The Climb tasks.

Instead of patching harbor's site-packages (the retired infra/harbor_patch/
approach), we plug subclasses in through harbor's official agent plugin
mechanism:

    harbor run -p <task> --agent-import-path climb_bench.harness:JailedTerminus2 ...

(``JailedCodex``, ``JailedClaudeCode``, ``JailedDSH`` and ``JailedKimiCli`` work the same
way. Install alongside harbor so its interpreter can import us:
``uv tool install harbor --with climb-bench``.)

Each Jailed class launches the agent's MAIN process through
``/usr/local/bin/bwrap_launch.sh`` (baked into task images; the source of
truth — and the jail's mechanics — is ``infra/coresident/bwrap_launch.sh``).
Only the main invocation is jailed; see ``JailedInstalledMixin`` for why the
auxiliary execs stay native.

Every class probes for the wrapper first (``test -x``) and fails closed when
the image does not ship it. Images without this wrapper use the corresponding
stock Harbor agent.

This module imports harbor and therefore only works inside harbor's venv;
``import climb_bench`` (without this submodule) stays harbor-free.
"""

from __future__ import annotations

import asyncio
import importlib.metadata
import re
import shlex
import tempfile
from typing import Any, override

from .research_phase import has_research_budget, research_phase
from .resume import DEADLINE_MARKER, RESUME_PROMPT, RESUME_SCRIPT, resume_loop

_HARBOR_PIN = "0.25.0"

try:
    _harbor_version = importlib.metadata.version("harbor")
except importlib.metadata.PackageNotFoundError:
    raise ImportError(
        "climb_bench.harness requires harbor (not installed in this "
        "environment). Install with: uv tool install harbor --with climb-bench"
    ) from None
if _harbor_version != _HARBOR_PIN:
    raise ImportError(
        f"climb_bench.harness is pinned to harbor=={_HARBOR_PIN} but found "
        f"{_harbor_version}. The Jailed* classes depend on {_HARBOR_PIN} internals "
        "(Terminus2.setup, TmuxSession._tmux_start_session, "
        "BaseInstalledAgent.exec_as_agent); re-verify them against the new "
        "harbor and bump _HARBOR_PIN in src/climb_bench/harness.py."
    )

from harbor.agents.installed.base import (  # noqa: E402
    BaseInstalledAgent,
    ErrorPattern,
)
from harbor.agents.installed.claude_code import ClaudeCode  # noqa: E402
from harbor.agents.installed.codex import Codex  # noqa: E402
from harbor.agents.installed.kimi_cli import KimiCli  # noqa: E402
from harbor.agents.terminus_2.terminus_2 import Terminus2  # noqa: E402
from harbor.agents.terminus_2.tmux_session import TmuxSession  # noqa: E402
from harbor.environments.base import BaseEnvironment  # noqa: E402
from harbor.llms.base import BaseLLM, LLMResponse  # noqa: E402
from harbor.models.agent.context import AgentContext  # noqa: E402
from harbor.models.trial.paths import EnvironmentPaths  # noqa: E402
from harbor.trial.errors import AgentTimeoutError  # noqa: E402

from . import dsh  # noqa: E402

#: Installed by task Dockerfiles (from infra/coresident/bwrap_launch.sh).
JAIL_WRAPPER = "/usr/local/bin/bwrap_launch.sh"


class JailCleanupFatal(BaseException):
    """Neither the agent jail nor its environment could be confirmed stopped."""


async def _wrapper_available(environment: BaseEnvironment) -> bool:
    """Probe the environment for the required executable jail wrapper."""
    result = await environment.exec(
        command=f"test -x {shlex.quote(JAIL_WRAPPER)}", timeout_sec=30
    )
    return result.return_code == 0


async def _upload_text(
    environment: BaseEnvironment, text: str, remote_path: str
) -> None:
    """Put ``text`` at ``remote_path`` through harbor's file upload.

    Used for everything the agent's main process reads instead of receiving in
    argv (the instruction, the resume script): a file's content is invisible to
    ``pkill -f``, an argument is not.
    """
    with tempfile.NamedTemporaryFile("w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        await environment.upload_file(f.name, remote_path)


# --------------------------------------------------------------------------- #
# installed/ agent family
# --------------------------------------------------------------------------- #
class JailedInstalledMixin:
    """Jail the main process of any ``BaseInstalledAgent`` subclass.

    Mechanism: ``run()`` probes for the wrapper and sets an instance flag for
    its duration; ``exec_as_agent()`` wraps a command as
    ``<wrapper> bash -c <quoted command>`` only while that flag is set AND the
    command contains ``_JAIL_MAIN_MARKER``. Only the agent's main invocation
    may be jailed: each bwrap invocation gets a fresh tmpfs ``/tmp``, so state
    that auxiliary run()-phase execs stage under the real ``/tmp`` (codex
    auth, kimi config) would be swallowed if those execs ran in a jail — and
    the setup()-phase installs need writable ``/usr`` etc., so they stay
    native anyway.

    A concrete class may additionally declare ``_JAIL_RESUME_CMD`` — the
    CLI's native continue-conversation command, as a template string. The
    jailed main command is then wrapped in ``resume_loop`` (uploaded to the
    container as a script, see resume.py) so a transient crash resumes the
    same conversation instead of scrapping the trial; a normal exit ends it.
    """

    #: Substring identifying the agent's MAIN command among run()-phase execs.
    #: Deliberately no default: a concrete class that forgets to set it fails
    #: loudly (AttributeError) instead of silently jailing every exec.
    _JAIL_MAIN_MARKER: str

    #: Optional resume command (data only; the mechanism is resume_loop).
    #: ``{model}`` and ``{cli_flags}`` are filled at exec time, so templates
    #: must not contain bash ``${...}`` — .format() would KeyError mid-trial.
    _JAIL_RESUME_CMD: str | None = None

    #: The resume loop's deadline marker plus the base patterns. The marker
    #: maps to AgentTimeoutError (deliberately outside ErrorPattern's
    #: annotated bound): job-level RetryConfig excludes timeouts by default,
    #: so a trial that used its full budget is graded, not retried from zero.
    #: Harbor 0.25.0 classifies the last matching error in the transcript.
    #: The loop emits its deadline on stderr after any earlier rate limit.
    #: An agent could fake the marker, but that only skews error-
    #: classification stats — it cannot change a score.
    ERROR_PATTERNS = [
        ErrorPattern(re.escape(DEADLINE_MARKER), AgentTimeoutError),  # type: ignore[arg-type]
        *BaseInstalledAgent.ERROR_PATTERNS,
    ]

    _jail_wrapper: str | None = None
    _jail_wrap_count: int = 0

    #: Paths the jailed MAIN process needs bound from the real filesystem
    #: (bwrap_launch.sh consumes TASK_BIND_RW / TASK_BIND_RO from env; missing
    #: paths are skipped there, so listing is safe). The wrapper already binds
    #: /app, /logs/agent and the socket dir on its own; here we only add
    #: /root (installed CLIs live there: nvm, ~/.local/bin) and, per concrete
    #: class, the CLI's private staging paths.
    _JAIL_BIND_RW: tuple[str, ...] = ("/root",)
    _JAIL_BIND_RO: tuple[str, ...] = ()

    def _jail_bind_prefix(self) -> str:
        """Env-assignment prefix merging our binds with the image's own lists.

        Double quotes keep ``${TASK_BIND_RW:-}`` unexpanded until the command
        runs inside the container, so Dockerfile-set task binds (e.g. /models)
        survive the merge.
        """
        rw = " ".join(self._JAIL_BIND_RW)
        ro = " ".join(self._JAIL_BIND_RO)
        return (
            f'TASK_BIND_RW="${{TASK_BIND_RW:-}} {rw}" TASK_BIND_RO="${{TASK_BIND_RO:-}} {ro}" '
        )

    @override
    async def run(
        self, instruction: str, environment: BaseEnvironment, context: AgentContext
    ) -> None:
        async with research_phase(environment, "native") as supervisor:
            if not await _wrapper_available(environment):
                raise RuntimeError(
                    f"{type(self).__name__} requires executable jail wrapper "
                    f"{JAIL_WRAPPER}; refusing to run unjailed. Images without this "
                    "wrapper use the corresponding stock Harbor agent."
                )

            self._jail_wrapper = supervisor + JAIL_WRAPPER
            self._jail_wrap_count = 0
            try:
                await super().run(instruction, environment, context)
            finally:
                self._jail_wrapper = None
            if self._jail_wrap_count != 1:
                raise RuntimeError(
                    f"{type(self).__name__}: expected exactly 1 run()-phase command "
                    f"to match _JAIL_MAIN_MARKER, wrapped {self._jail_wrap_count}. "
                    "0 means the parent's main command changed shape and the run "
                    "was NOT jailed; >1 means auxiliary execs were jailed too and "
                    "their staged state landed on a throwaway jail tmpfs."
                )

    def _resume_command(self) -> str:
        """Fill the class's resume template with run()-time values."""
        assert self._JAIL_RESUME_CMD is not None
        return self._JAIL_RESUME_CMD.format(
            # Use Harbor's parsing policy, including namespaces and raw slugs.
            # Claude passes the model via ANTHROPIC_MODEL instead.
            model=shlex.quote(self._parse_model_name(self.model_name)[1])
            if self.model_name else "",
            cli_flags=self.build_cli_flags(),
        )

    async def _stage_main_command(
        self, environment: BaseEnvironment, command: str
    ) -> str:
        """Hook for a concrete class to rewrite the main command before it is
        jailed (e.g. move the instruction from argv into a file)."""
        return command

    @override
    async def exec_as_agent(
        self,
        environment: BaseEnvironment,
        command: str,
        env: dict[str, str] | None = None,
        cwd: str | None = None,
        timeout_sec: int | None = None,
    ) -> Any:
        if self._jail_wrapper and self._JAIL_MAIN_MARKER in command:
            self._jail_wrap_count += 1
            if self._jail_wrap_count > 1 and self._jail_wrapper != JAIL_WRAPPER:
                raise RuntimeError("A protected research window cannot launch a second native jail")
            command = await self._stage_main_command(environment, command)
            if self._JAIL_RESUME_CMD is not None:
                script = resume_loop(command, self._resume_command())
                await _upload_text(environment, script, RESUME_SCRIPT)
                command = f"bash {RESUME_SCRIPT}"
            command = (
                f"{self._jail_bind_prefix()}{self._jail_wrapper} "
                f"bash -c {shlex.quote(command)}"
            )
        return await super().exec_as_agent(
            environment, command, env=env, cwd=cwd, timeout_sec=timeout_sec
        )


class JailedDSH(JailedInstalledMixin, dsh._DSH):
    """Use one native DSH session under the shared wall-clock deadline."""

    _JAIL_MAIN_MARKER = dsh.MAIN
    _JAIL_RESUME_CMD = dsh.command(resume=True)


class JailedCodex(JailedInstalledMixin, Codex):
    """Codex with only the main ``codex exec`` invocation jailed.

    Prompts reach codex on stdin, never in argv: with the instruction in argv
    (stock harbor's ``codex exec ... -- '<instruction>'``) an agent running
    ``pkill -f <any substring of the task text>`` matched every process in its
    own launcher chain and ended the trial (muon-codex 2026-09-01, exit 143).
    ``-`` as the prompt argument reads stdin, for ``codex exec`` and
    ``codex exec resume`` alike (verified on codex 0.137.0, the pinned CLI).

    Extra binds:
    - /installed-agent/codex-home (rw): CODEX_HOME — config and sessions,
    - /tmp/codex-secrets (rw): the uploaded auth.json.
    """

    _JAIL_MAIN_MARKER = "codex exec "  # verified unique in 0.25.0 Codex.run()

    #: The task instruction, uploaded here by ``_stage_main_command``.
    _INSTRUCTION_FILE = "/logs/agent/task-instruction.md"

    #: ``codex exec resume --last`` continues the newest session for the cwd
    #: and appends to the original rollout file. Flags mirror the 0.25.0 main
    #: command (``codex exec resume`` accepts them all, verified on 0.137.0);
    #: env (CODEX_HOME, keys) is inherited from the main docker exec. The
    #: ``tee -a`` (vs the main command's truncating ``tee``) is deliberate.
    _JAIL_RESUME_CMD = (
        "if [ -s ~/.nvm/nvm.sh ]; then . ~/.nvm/nvm.sh; fi; "
        "codex exec resume --last "
        "--dangerously-bypass-approvals-and-sandbox "
        "--skip-git-repo-check "
        "--model {model} "
        "--json "
        "--enable unified_exec "
        "{cli_flags} "
        f"-- - 2>&1 <{RESUME_PROMPT} | tee -a /logs/agent/codex.txt"
    )

    _JAIL_BIND_RW = JailedInstalledMixin._JAIL_BIND_RW + (
        Codex._REMOTE_CODEX_HOME.as_posix(),
        Codex._REMOTE_CODEX_SECRETS_DIR.as_posix(),
    )

    @override
    async def install(self, environment: BaseEnvironment) -> None:
        """Skip unused ``nodejs``/``npm``/``ripgrep`` apt installs on non-Alpine images.

        On glibc containers without ``apk``/musl, Codex installs Node 22 via
        ``nvm`` over HTTPS and never uses distro ``nodejs``/``npm``. Running
        ``apt-get install nodejs npm`` upgrades shared system libraries linked
        by frozen physical toolchains (e.g. ``klayout`` in
        ``chip_design_flow_optimization``) and fails runtime manifest checks.
        """
        if await self._installed_codex_satisfies_version(environment):
            self.logger.debug("Codex is already available at the requested version")
            return

        musl_check = await environment.exec(
            command="ldd --version 2>&1 | grep -qi musl || [ -f /etc/alpine-release ]",
            user="root",
        )
        use_distro_npm = musl_check.return_code == 0
        dependencies = (
            ("curl", "bash", "nodejs", "npm", "ripgrep")
            if use_distro_npm
            else ("curl", "bash")
        )
        await self.ensure_system_dependencies(environment, dependencies)
        version_spec = f"@{self._version}" if self._version else "@latest"
        await self.exec_as_agent(
            environment,
            command=(
                "set -euo pipefail; "
                "if ldd --version 2>&1 | grep -qi musl || [ -f /etc/alpine-release ]; then"
                f"  npm install -g @openai/codex{version_spec};"
                " else"
                "  curl -o- https://raw.githubusercontent.com/nvm-sh/nvm/v0.40.2/install.sh | bash &&"
                '  export NVM_DIR="$HOME/.nvm" &&'
                '  \\. "$NVM_DIR/nvm.sh" || true &&'
                "  command -v nvm &>/dev/null || { echo 'Error: NVM failed to load' >&2; exit 1; } &&"
                "  nvm install 22 && nvm alias default 22 && npm -v &&"
                f"  npm install -g @openai/codex{version_spec};"
                " fi && "
                "codex --version"
            ),
            env={"NVM_NODEJS_ORG_MIRROR": "https://nodejs.org/dist"},
        )
        await self.exec_as_root(
            environment,
            command=(
                "for bin in node codex; do"
                '  BIN_PATH="$(which "$bin" 2>/dev/null || true)";'
                '  if [ -n "$BIN_PATH" ] && [ "$BIN_PATH" != "/usr/local/bin/$bin" ]; then'
                '    ln -sf "$BIN_PATH" "/usr/local/bin/$bin";'
                "  fi;"
                " done"
            ),
        )

    @override
    async def _stage_main_command(
        self, environment: BaseEnvironment, command: str
    ) -> str:
        """Move the instruction out of codex's argv into ``_INSTRUCTION_FILE``.

        0.25.0's Codex.run() builds ``codex exec <flags> -- <quoted instruction>
        2>&1 </dev/null | tee <log>``. The first `` -- `` ends the flags (which
        we control) and the last redirect+tee is harbor's, so the quoted
        instruction is exactly what sits between them; anything else means the
        parent changed shape and we refuse to guess.
        """
        head, dashes, rest = command.partition(" -- ")
        quoted, tail_sep, tail = rest.rpartition(" 2>&1 </dev/null | tee ")
        words = shlex.split(quoted) if dashes and tail_sep else []
        if len(words) != 1:
            raise RuntimeError(
                f"{type(self).__name__}: codex main command changed shape, "
                f"cannot locate the instruction in: {command[:200]!r}"
            )
        await _upload_text(environment, words[0], self._INSTRUCTION_FILE)
        return f"{head} -- - 2>&1 <{self._INSTRUCTION_FILE} | tee {tail}"

    @override
    async def exec_as_agent(
        self,
        environment: BaseEnvironment,
        command: str,
        env: dict[str, str] | None = None,
        cwd: str | None = None,
        timeout_sec: int | None = None,
    ) -> Any:
        """Make the staged auth file readable by the outer jail identity.

        Docker's bind-backed ``upload_file`` preserves the host owner, while
        the main Codex command can run as a different outer-container user.
        Inner user-namespace root cannot bypass those outer-file permissions,
        so a mode-0600 auth file with the host UID otherwise looks present but
        is unreadable and Codex silently falls back to an empty API key.  Bind
        ownership to the exact user that will invoke bubblewrap immediately
        before the one jailed main command.  The file remains mode 0600 and is
        still exposed only through the existing private Codex bind.
        """
        if self._jail_wrapper and self._JAIL_MAIN_MARKER in command:
            identity = await super().exec_as_agent(
                environment,
                "id -u; id -g",
                timeout_sec=30,
            )
            values = str(identity.stdout).strip().splitlines()
            if (
                identity.return_code != 0
                or len(values) != 2
                or any(re.fullmatch(r"[0-9]+", value) is None for value in values)
            ):
                raise RuntimeError(
                    "JailedCodex could not resolve the outer jail identity"
                )
            uid, gid = values
            auth_path = Codex._REMOTE_CODEX_SECRETS_DIR / "auth.json"
            repair = await self.exec_as_root(
                environment,
                command=(
                    f"if [ -e {shlex.quote(auth_path.as_posix())} ]; then "
                    f"chown {uid}:{gid} {shlex.quote(auth_path.as_posix())} && "
                    f"chmod 600 {shlex.quote(auth_path.as_posix())}; fi"
                ),
                timeout_sec=30,
            )
            if repair.return_code != 0:
                raise RuntimeError(
                    "JailedCodex could not secure the staged auth file for the jail"
                )
        return await super().exec_as_agent(
            environment,
            command,
            env=env,
            cwd=cwd,
            timeout_sec=timeout_sec,
        )


class JailedSub2APICodex(JailedCodex):
    """Jailed Codex pinned to Evolvent's public Responses API gateway.

    The built-in OpenAI provider may attempt the official OpenAI WebSocket
    endpoint before falling back to HTTP. A named provider with WebSockets
    disabled keeps both the initial run and resume loop on the intended
    gateway. The API key is still supplied at runtime as ``OPENAI_API_KEY``.
    """

    _PROVIDER_ID = "sub2api"
    _BASE_URL = "https://llmapi.evolvent.co/v1"

    @override
    def build_cli_flags(self) -> str:
        inherited = super().build_cli_flags()
        provider_flags = shlex.join(
            [
                "-c",
                f'model_provider="{self._PROVIDER_ID}"',
                "-c",
                f'model_providers.{self._PROVIDER_ID}.name="Sub2API"',
                "-c",
                f'model_providers.{self._PROVIDER_ID}.base_url="{self._BASE_URL}"',
                "-c",
                f'model_providers.{self._PROVIDER_ID}.env_key="OPENAI_API_KEY"',
                "-c",
                f'model_providers.{self._PROVIDER_ID}.wire_api="responses"',
                "-c",
                f"model_providers.{self._PROVIDER_ID}.supports_websockets=false",
            ]
        )
        return " ".join(part for part in (inherited, provider_flags) if part)


class JailedClaudeCode(JailedInstalledMixin, ClaudeCode):
    """ClaudeCode with only the main ``claude --verbose`` invocation jailed.

    Harbor supplies the instruction through a temporary environment variable
    and pipes it to stdin, keeping task text out of the launcher argv.

    CLAUDE_CONFIG_DIR (/logs/agent/sessions in 0.25.0) sits
    under the wrapper's automatic /logs/agent bind, and the CLI lives under
    the mixin's /root bind (~/.local/bin).
    """

    _JAIL_MAIN_MARKER = "claude --verbose"  # verified unique in 0.25.0 ClaudeCode.run()

    _JAIL_BIND_RO = JailedInstalledMixin._JAIL_BIND_RO + (
        ClaudeCode._REMOTE_SETTINGS_DIR.as_posix(),
    )

    #: ``claude --continue`` picks up the cwd's latest conversation and
    #: appends to its jsonl. Flags mirror the 0.25.0 main command; the model
    #: rides in via the inherited ANTHROPIC_MODEL env. Known limitation:
    #: after a resume, harbor's cost_usd underestimates — its parser reads
    #: only the first result line (claude_code.py:589-618).
    _JAIL_RESUME_CMD = (
        'export PATH="$HOME/.local/bin:$PATH"; '
        "claude --continue --verbose --output-format=stream-json "
        "{cli_flags} "
        "--print -- 'Continue working on the task.' "
        "2>&1 </dev/null | tee -a /logs/agent/claude-code.txt"
    )

    @override
    def _resume_command(self) -> str:
        command = super()._resume_command()
        if self.config_source is not None:
            command = command.replace(
                "claude --continue ",
                f"claude --continue --settings {shlex.quote(self._REMOTE_SETTINGS_PATH.as_posix())} ",
                1,
            )
        return command

    @override
    async def install(self, environment: BaseEnvironment) -> None:
        """Skip ``nodejs``/``npm`` on non-Alpine images where ``bootstrap.sh`` installs the standalone binary.

        On glibc containers without ``apk``, Claude Code installs via Anthropic's
        HTTPS ``bootstrap.sh`` standalone binary and never invokes ``node`` or
        ``npm``. Requiring ``nodejs``/``npm`` there triggers unencrypted port-80
        ``apt-get update`` calls against ``archive.ubuntu.com:80``, which time out
        on port-80-filtered GPU clusters while HTTPS (:443) works normally.
        """
        if await self._installed_claude_satisfies_version(environment):
            self.logger.debug(
                "Claude Code is already available at the requested version"
            )
            return

        apk_check = await environment.exec(
            command="command -v apk >/dev/null 2>&1",
            user="root",
        )
        use_apk = apk_check.return_code == 0
        dependencies = (
            ("curl", "bash", "nodejs", "npm", "procps")
            if use_apk
            else ("curl", "bash", "procps")
        )
        await self.ensure_system_dependencies(environment, dependencies)
        version_flag = f" {self._version}" if self._version else ""
        install_step = (
            f"npm install -g @anthropic-ai/claude-code{'@' + self._version if self._version else ''}"
            if use_apk
            else f"curl -fsSL https://downloads.claude.ai/claude-code-releases/bootstrap.sh | bash -s --{version_flag}"
        )
        await self.exec_as_agent(
            environment,
            command=(
                "set -euo pipefail; "
                f"{install_step} && "
                "echo 'export PATH=\"$HOME/.local/bin:$PATH\"' >> ~/.bashrc && "
                'export PATH="$HOME/.local/bin:$PATH" && '
                "claude --version"
            ),
        )


class JailedKimiCli(JailedInstalledMixin, KimiCli):
    """KimiCli with only the main ``kimi --config-file`` invocation jailed.

    Extra binds (bare literals in 0.25.0 KimiCli — no constants to reference):
    - /tmp/kimi-config.json (ro): CLI config staged by an earlier exec,
    - /tmp/kimi-mcp.json (ro): optional MCP config, likewise staged.
    """

    _JAIL_MAIN_MARKER = "kimi --config-file"  # verified unique in 0.25.0 KimiCli.run()

    _JAIL_BIND_RO = JailedInstalledMixin._JAIL_BIND_RO + (
        "/tmp/kimi-config.json",
        "/tmp/kimi-mcp.json",
    )


# --------------------------------------------------------------------------- #
# terminus-2
# --------------------------------------------------------------------------- #
class _NonEmptyHistoryLLM(BaseLLM):
    """Repair outgoing assistant history while preserving raw replies and metrics."""

    def __init__(self, model: BaseLLM):
        self._model = model

    @override
    async def call(
        self,
        prompt: str,
        *,
        message_history: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> LLMResponse:
        messages = []
        for message in message_history or []:
            if message["role"] == "assistant" and not message.get("content"):
                message = {**message, "content": "[No text was returned.]"}
                # Responses API must receive the repaired history, not the old chain.
                kwargs.pop("previous_response_id", None)
            messages.append(message)
        return await self._model.call(prompt, message_history=messages, **kwargs)

    @override
    def get_model_context_limit(self) -> int:
        return self._model.get_model_context_limit()

    @override
    def get_model_output_limit(self) -> int | None:
        return self._model.get_model_output_limit()


class JailedTmuxSession(TmuxSession):
    """TmuxSession whose pane command is launched through the jail wrapper.

    The pane created by ``_tmux_start_session`` IS the shell the model uses
    for the whole episode, so the jail must be applied to the pane command
    itself. We rewrite the parent's command string instead of rebuilding it,
    and demand exactly one ``'bash --login'`` occurrence — if 0.25.0's shape
    ever differs from what we verified, this raises rather than starting an
    unjailed pane. The wrapper path contains no quotes, so splicing it inside
    the existing single-quoted pane command keeps the string valid shell:
    ``tmux new-session ... '<wrapper> bash --login' \\; pipe-pane ...``.
    """

    _PANE_NEEDLE = "'bash --login'"
    _ALREADY_GONE_MARKERS = (
        "no server running",
        "can't find session",
    )

    def __init__(self, *args: Any, jail_wrapper: str | None = None, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self._jail_wrapper = jail_wrapper
        self._started_once = False
        self._restarting = False

    @property
    def _tmux_start_session(self) -> str:
        base = super()._tmux_start_session
        if not self._jail_wrapper:
            jailed = base
        else:
            if base.count(self._PANE_NEEDLE) != 1:
                raise RuntimeError(
                    "JailedTmuxSession: expected exactly one occurrence of "
                    f"{self._PANE_NEEDLE} in the tmux start command; harbor's pane "
                    f"command changed shape. Command was: {base!r}"
                )
            jailed = base.replace(
                self._PANE_NEEDLE, f"'{self._jail_wrapper} bash --login'"
            )
        if self._restarting:
            truncate = f"'cat > {self._logging_path}'"
            append = f"'cat >> {self._logging_path}'"
            if jailed.count(truncate) != 1:
                raise RuntimeError(
                    "JailedTmuxSession: expected exactly one pane-log redirect "
                    f"while restarting. Command was: {jailed!r}"
                )
            jailed = jailed.replace(truncate, append)
        return jailed

    async def _session_is_present(self) -> bool:
        """Check the exact session target and fail closed on unknown errors."""
        target = shlex.quote(f"={self._session_name}")
        tmux = "PATH=/usr/bin:/usr/local/bin:/bin:/usr/sbin:/sbin tmux"
        result = await self.environment.exec(
            command=f"{tmux} has-session -t {target}",
            user=self._user,
            timeout_sec=10,
        )
        if result.return_code == 0:
            return True
        detail = str(result.stderr or result.stdout or "").strip()
        if any(marker in detail.lower() for marker in self._ALREADY_GONE_MARKERS):
            return False
        raise RuntimeError(
            f"Failed to inspect tmux session {self._session_name!r}: {detail}"
        )

    async def _restart_missing_session(self) -> None:
        """Recreate a vanished jailed pane without truncating prior logs."""
        remote_recording = self._remote_asciinema_recording_path
        self._remote_asciinema_recording_path = None
        self._restarting = True
        try:
            await super().start()
        finally:
            self._restarting = False
            self._remote_asciinema_recording_path = remote_recording
        self._started_once = True

    @override
    async def start(self) -> None:
        await super().start()
        self._started_once = True

    @override
    async def send_keys(
        self,
        keys: str | list[str],
        block: bool = False,
        min_timeout_sec: float = 0.0,
        max_timeout_sec: float = 180.0,
    ) -> None:
        # A model command such as `set -e` can terminate its login shell on a
        # later nonzero diagnostic. Harbor otherwise discovers that only when
        # its next send-keys fails and discards the whole trial. Recreate the
        # same exact jailed session before delivery; `/app` state survives in
        # the environment, so the agent can continue from the visible files.
        if self._started_once and not self._restarting:
            if not await self._session_is_present():
                await self._restart_missing_session()
        await super().send_keys(
            keys=keys,
            block=block,
            min_timeout_sec=min_timeout_sec,
            max_timeout_sec=max_timeout_sec,
        )

    async def terminate(self) -> None:
        """Stop this session idempotently; bwrap reaps its PID namespace."""
        target = shlex.quote(f"={self._session_name}")
        tmux = "PATH=/usr/bin:/usr/local/bin:/bin:/usr/sbin:/sbin tmux"
        result = await self.environment.exec(
            command=f"{tmux} kill-session -t {target}",
            user=self._user,
            timeout_sec=10,
        )
        if result.return_code != 0:
            # Only the exact absent-session outcomes are idempotent success.
            # A sibling session name or a different return code is an error.
            detail = str(result.stderr or result.stdout or "").strip()
            already_gone = result.return_code == 1 and (
                detail.startswith("no server running on ")
                or detail == f"can't find session: {self._session_name}"
            )
            if already_gone:
                return
            raise RuntimeError(
                f"Failed to terminate tmux session {self._session_name!r}: {detail}"
            )


class JailedTerminus2(Terminus2):
    """Terminus2 whose tmux pane runs inside the bwrap jail.

    ``setup()`` follows 0.25.0's Terminus2.setup with
    ``JailedTmuxSession`` substituted, rather than temporarily swapping the
    ``TmuxSession`` name in harbor's module namespace around ``super().setup()``:
    a module-global swap would race against concurrently-running plain
    Terminus2 trials in the same process, while this copy touches nothing
    shared. The jail must be decided here — the pane starts during setup(),
    long before run() (a retired patch that decided it at run time never
    jailed the pane at all).

    Replication couples us to Harbor's ``options`` and private attributes
    (``_extra_env``, ``_session``); the import-time version pin plus the smoke
    checks keep that coupling honest.
    """

    @override
    def _init_llm(self, *args: Any, **kwargs: Any) -> BaseLLM:
        # Chat, truncation recovery and summarization all replay assistant turns (#227).
        return _NonEmptyHistoryLLM(super()._init_llm(*args, **kwargs))

    def _new_session(self, environment: BaseEnvironment) -> JailedTmuxSession:
        recording = self.options.record_terminal_session
        return JailedTmuxSession(
            session_name=self.name(),
            environment=environment,
            logging_path=EnvironmentPaths.agent_dir / "terminus_2.pane",
            local_asciinema_recording_path=(
                environment.trial_paths.agent_dir / "recording.cast"
                if recording
                else None
            ),
            remote_asciinema_recording_path=(
                EnvironmentPaths.agent_dir / "recording.cast" if recording else None
            ),
            pane_width=self.options.tmux_pane_width,
            pane_height=self.options.tmux_pane_height,
            extra_env=self._extra_env,
            user=environment.default_user,
            jail_wrapper=JAIL_WRAPPER,
        )

    async def _stop_session(self) -> bool:
        """Finish cleanup despite cancellation; fail closed if it cannot finish."""
        session = self._session
        if session is None:
            return False
        cleanup = asyncio.create_task(asyncio.wait_for(session.terminate(), timeout=15))
        caller_cancelled = False
        while not cleanup.done():
            try:
                await asyncio.shield(cleanup)
            except asyncio.CancelledError:
                caller_cancelled = True
            except Exception:
                pass  # Report the task's exception once, below.
        self._session = None
        try:
            cleanup.result()
        except BaseException as exc:
            if has_research_budget(getattr(session, "environment", None)):
                # The surrounding research phase stops the owned sandbox and
                # Harbor records this trial failure before it starts grading.
                raise RuntimeError("Failed to terminate the protected research pane") from exc
            raise JailCleanupFatal("Failed to terminate jailed tmux session") from exc
        return caller_cancelled

    @override
    async def setup(self, environment: BaseEnvironment) -> None:
        if not await _wrapper_available(environment):
            raise RuntimeError(
                f"{type(self).__name__} requires executable jail wrapper "
                f"{JAIL_WRAPPER}; refusing to start an unjailed pane. Images "
                "without this wrapper use the stock Terminus2 agent."
            )
        if has_research_budget(environment):
            # Open the first interactive shell under the same clock as its model.
            return
        self._session = self._new_session(environment)
        try:
            await self._session.start()
        except BaseException:
            await self._stop_session()
            raise

    @override
    async def run(
        self, instruction: str, environment: BaseEnvironment, context: AgentContext
    ) -> None:
        async with research_phase(environment, "terminus") as supervisor:
            if supervisor and self._session is not None:
                raise RuntimeError("The protected research window needs a fresh pane")
            if self._session is None:  # Harbor reuses one agent across multi-step runs.
                self._session = self._new_session(environment)
                if supervisor:
                    # The session reuses this command for each replacement pane.
                    self._session._jail_wrapper = supervisor + JAIL_WRAPPER
                try:
                    await self._session.start()
                except BaseException:
                    await self._stop_session()
                    raise
            completed = False
            try:
                await super().run(instruction, environment, context)
                completed = True
            finally:
                caller_cancelled = await self._stop_session()
                if caller_cancelled and (completed or supervisor):
                    raise asyncio.CancelledError
