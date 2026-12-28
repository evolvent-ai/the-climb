"""Research and final-verifier handoff for tasks that declare a protected budget."""
from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
import json
import math
from pathlib import Path
import tomllib
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from harbor.environments.base import BaseEnvironment, ExecResult


BUDGET = "/usr/bin/python3 -I /opt/task_grader/research_budget.py"
SESSION = "/usr/bin/python3 -I /opt/task_grader/research_session.py"
AGENT_SECONDS = 43200
FINAL_SECONDS = 7200
# The guest kills the agent body 100 seconds before the research cutoff. End a
# host-driven tmux conversation earlier; allow a native CLI time to return its
# exit status. Seal, drain and admission still belong to the research window.
BODY_SECONDS = {"terminus": AGENT_SECONDS - 140, "native": AGENT_SECONDS - 60}


def runtime_options(environment_dir: Path | None) -> dict:
    if environment_dir is None:
        return {}
    try:
        with (environment_dir.parent / "task.toml").open("rb") as source:
            runtime = tomllib.load(source).get("metadata", {}).get("runtime", {})
    except FileNotFoundError:
        return {}
    if not isinstance(runtime, dict) or any(
        type(runtime[key]) is not bool for key in ("research_budget", "modal_vm_runtime") if key in runtime
    ):
        raise ValueError("Task metadata.runtime flags must be booleans")
    return runtime


def has_research_budget(environment: BaseEnvironment) -> bool:
    # The shared environment froze its task requirements before provisioning.
    configured = getattr(environment, "_research_budget", None)
    if type(configured) is bool:
        return configured
    return runtime_options(getattr(environment, "environment_dir", None)).get("research_budget", False)


async def _control(
    environment: BaseEnvironment, command: str, timeout: int = 10, *, check: bool = True,
) -> ExecResult:
    try:
        async with asyncio.timeout(timeout):
            result = await environment.exec(command=command, user="root", timeout_sec=timeout)
    except TimeoutError as exc:
        # Harbor treats raw TimeoutError as a gradable agent timeout.
        raise RuntimeError(f"Research control response timed out after {timeout}s: {command}") from exc
    if check and result.return_code != 0:
        raise RuntimeError(f"Research control failed: {command}")
    return result


async def _confirm_terminal(environment: BaseEnvironment, profile: str, start: dict) -> None:
    # tmux can acknowledge kill-session just before its pane supervisor finishes
    # waitpid and publishes the receipt. Poll only completed negative replies.
    program = SESSION if profile == "terminus" else BUDGET
    async with asyncio.timeout(15):
        while True:
            result = await _control(environment, f"{program} terminal", check=False)
            if result.return_code == 0:
                break
            if profile == "native":
                raise RuntimeError("The native jail has no terminal receipt")
            await asyncio.sleep(0.1)
    record = json.loads(result.stdout)
    if record["started_monotonic"] != start["started_monotonic"]:
        raise RuntimeError("The jail terminal receipt belongs to another research window")
    if profile == "terminus":
        if record["boot_id"] != start["boot_id"] or not record.get("panes"):
            raise RuntimeError("The guest did not confirm all research panes")
    elif type(record.get("return_code")) is not int:
        raise RuntimeError("The guest did not confirm native jail exit")


async def _stop_on_failure(environment: BaseEnvironment) -> None:
    stop = asyncio.create_task(asyncio.wait_for(environment.stop(delete=True), 120))
    interrupted = False
    while not stop.done():
        try:
            await asyncio.shield(stop)
        except asyncio.CancelledError:
            interrupted = True
        except Exception:
            break
    try:
        stop.result()
    except BaseException as exc:
        raise RuntimeError("Research handoff failed and environment termination is unconfirmed") from exc
    if interrupted:
        raise asyncio.CancelledError


@asynccontextmanager
async def research_phase(
    environment: BaseEnvironment, profile: Literal["native", "terminus"],
) -> AsyncIterator[str]:
    """Yield the trusted jail command prefix, then finish before Harbor collects files."""
    if not has_research_budget(environment):
        yield ""
        return
    from harbor.agents.installed.base import NonZeroAgentExitCodeError
    from harbor.trial.errors import AgentTimeoutError

    pending_error = None
    try:
        if environment.default_user not in (None, "root", 0, "0"):
            raise RuntimeError("The protected research controller requires a root outer user")
        begin = getattr(environment, "begin_research_window", None)
        if begin is not None:
            begin(AGENT_SECONDS + FINAL_SECONDS)
        body_deadline = asyncio.get_running_loop().time() + BODY_SECONDS[profile]
        start = json.loads((await _control(environment, f"{BUDGET} start", timeout=60)).stdout)
        if (start["agent_seconds"], start["final_seconds"], start["total_seconds"]) != (
            AGENT_SECONDS, FINAL_SECONDS, AGENT_SECONDS + FINAL_SECONDS,
        ) or not math.isfinite(start["started_monotonic"]) or not start["boot_id"]:
            raise RuntimeError("The guest started an unexpected research budget")
        deadline = asyncio.timeout_at(body_deadline)
        try:
            async with deadline:
                yield f"{SESSION if profile == 'terminus' else BUDGET} agent -- "
        except (AgentTimeoutError, NonZeroAgentExitCodeError) as exc:
            pending_error = exc
        except TimeoutError:
            # The guest supervises native CLIs and should return first. Losing
            # their host await leaves the remote execution outcome ambiguous.
            if not deadline.expired() or profile == "native":
                raise
            pending_error = AgentTimeoutError("Research body reached its deadline")

        if asyncio.current_task().cancelling():
            raise asyncio.CancelledError
        await _confirm_terminal(environment, profile, start)
        drain = json.loads((await _control(environment, f"{BUDGET} drain", timeout=40)).stdout)
        if drain.get("ok") is not True or drain.get("draining") is not True:
            raise RuntimeError("The guest did not confirm feedback drain")
        await _control(environment, f"{BUDGET} admit {profile}")
        logger = getattr(environment, "logger", None)
        if logger is not None:
            logger.info("Research window %s admitted for final verification after %s jail exit and feedback drain",
                        start["started_monotonic"], profile)
    except BaseException as exc:
        try:
            await _stop_on_failure(environment)
        except RuntimeError as shutdown_error:
            raise RuntimeError(
                f"Research handoff failed ({type(exc).__name__}: {exc}). "
                "The sandbox's terminal state is also unconfirmed."
            ) from shutdown_error
        if isinstance(exc, TimeoutError):
            raise RuntimeError("Research handoff timed out before admission") from exc
        raise
    if pending_error is not None:
        raise pending_error
