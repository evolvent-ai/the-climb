"""Pinned DSH adapter and public ATIF projection for the co-resident harness."""

from __future__ import annotations

from datetime import UTC, datetime
from hashlib import file_digest
import json
import os
from pathlib import Path
import shlex
import tempfile
from typing import Any, Literal
from urllib.parse import urlsplit

from harbor.agents.capabilities import AgentCapabilities
from harbor.agents.installed.base import BaseInstalledAgent
from harbor.agents.options import InstalledAgentOptions
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext
from harbor.models.trajectories import Trajectory
import yaml

from .resume import RESUME_PROMPT

VERSION = "0.3.0-rc.3"
INSTALL = "/usr/local/lib/climb-dsh"
CLI = f"{INSTALL}/bin/node {INSTALL}/node_modules/@deepseek-ai/dsh/lib/bin.js"
MAIN = f"{CLI} headless"
PROFILE = f"{INSTALL}/profile.yml"
INSTRUCTION = "/logs/agent/dsh-instruction.txt"
EVENTS = "dsh-events.jsonl"
SESSION = "/logs/agent/dsh-session-id"


class DSHOptions(InstalledAgentOptions):
    version: Literal["0.3.0-rc.3"] = VERSION
    reasoning_effort: Literal["max"] = "max"


def profile(model: str, endpoint: str) -> list[dict]:
    """Configure one OpenAI-compatible DeepSeek thinking route, without credentials."""
    url = urlsplit(endpoint)
    if (url.scheme != "https" or not url.hostname or url.username is not None
            or url.query or url.fragment):
        raise ValueError("DSH_BASE_URL must be an HTTPS API root without credentials")
    gateway = {
        "api": "openai-completions",
        "apiKeyEnv": "DSH_GATEWAY_API_KEY",
        "baseURL": endpoint.rstrip("/"),
        "reasoning": "max",
        "models": [{
            "id": model,
            "contextWindow": 1048576,
            "maxTokens": 393216,
            # The OpenAI route accepts reasoning_effort but rejects an extra
            # top-level thinking object. DSH still returns tool-call reasoning.
            "compat": {"maxTokensField": "max_tokens", "thinkingFormat": "openai"},
            "reasoningEfforts": {"max": "max"},
        }],
    }
    # Keep one measured conversation. No title requests, delegated runs, or web tools.
    disabled = (
        "session-title-llm", "session-telemetry-otel", "tool-plugin-manager",
        "tool-web", "tool-agent-team", "tool-workflow", "tool-subagent",
        "tool-subagent-fork", "tool-subagent-control",
    )
    return [
        {"id": "llm-pi-ai", "config": {"providers": {"gateway": gateway}}},
        {"id": "agent-default-model", "config": {"provider": "gateway", "model": model}},
        *[{"id": key, "disabled": True} for key in disabled],
        {"insert": [{"id": "climb-recorder", "name": f"{INSTALL}/recorder.mjs"}]},
    ]


def command(resume: bool = False) -> str:
    # The outer bwrap jail owns filesystem and process isolation, including on resume.
    prompt = RESUME_PROMPT if resume else INSTRUCTION
    session = f' --session-id "$(cat {SESSION})"' if resume else ""
    guard = f"test -s {SESSION} || exit 1; " if resume else ""
    return (
        f"{guard}umask 077; export PATH={INSTALL}/bin:$PATH; "
        f"exec {MAIN} --patch {PROFILE} --json --permission-mode danger-full-access "
        f"--approval-policy never{session} - < {prompt} >/dev/null 2>$DSH_HOME/stderr"
    )


def _arguments(value: Any) -> dict:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return {"raw": value}
    return value if isinstance(value, dict) else {"raw": value}


def trajectory(path: Path, model: str) -> Trajectory:
    """Preserve tool links and partial final turns without inventing a closing reply."""
    session = route = end = None
    steps: list[dict] = []
    pending: dict[str, dict] = {}
    attempts = 0
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.endswith("\n"):  # An interrupted write cannot be a committed event.
                end = "interrupted"
                break
            event = json.loads(line)
            session = session or event["session"]
            if session != event["session"]:
                raise ValueError("Mixed DSH sessions")
            kind = event["type"]
            if kind == "turn/start":
                end = None
            elif kind == "turn/end":
                end = event.get("reason")
            elif kind == "request/context":
                route = event["model"]
                if event["provider"] != "gateway" or route != model:
                    raise ValueError("Unexpected DSH provider or model")
            elif kind == "assistant/attempt":
                attempts += 1
            elif kind in ("user/message", "assistant/message"):
                step: dict[str, Any] = {
                    "step_id": len(steps) + 1,
                    "timestamp": datetime.fromtimestamp(event["time"] / 1000, UTC).isoformat(),
                    "source": "user" if kind == "user/message" else "agent",
                    "message": event["text"],
                }
                steps.append(step)
                if kind == "user/message":
                    continue
                step.update(model_name=model, reasoning_effort="max")
                if usage := event.get("usage"):
                    cached = usage.get("cached", 0)
                    step["metrics"] = {
                        "prompt_tokens": usage["input"] + cached + usage.get("written", 0),
                        "cached_tokens": cached,
                        "completion_tokens": usage["output"],
                    }
                for call in event["calls"]:
                    cid = call["id"]
                    if cid in pending:
                        raise ValueError("Duplicate pending DSH call")
                    pending[cid] = step
                    step.setdefault("tool_calls", []).append({
                        "tool_call_id": cid, "function_name": call["name"],
                        "arguments": _arguments(call["args"]),
                    })
            elif kind == "tool/result":
                target = pending.pop(event["id"])
                target.setdefault("observation", {"results": []})["results"].append({
                    "source_call_id": event["id"], "content": event["text"],
                    "extra": {"is_error": event["error"]},
                })

    replies = [s for s in steps if s["source"] == "agent"]
    if not route or not replies or steps[0]["source"] != "user":
        raise ValueError("Missing DSH route, instruction, or model response")
    totals = {"total_steps": len(steps)}
    if all("metrics" in s for s in replies):
        for key in ("prompt_tokens", "completion_tokens", "cached_tokens"):
            totals[f"total_{key}"] = sum(s["metrics"][key] for s in replies)
    return Trajectory.model_validate({
        "schema_version": "ATIF-v1.7", "session_id": session,
        "agent": {"name": "dsh", "version": VERSION, "model_name": model},
        "steps": steps, "final_metrics": totals,
        "extra": {"turn_end": end or "interrupted", "pending_calls": len(pending),
                  "retry_events": attempts},
    })


class _DSH(BaseInstalledAgent):
    """Installed CLI portion of JailedDSH. Only the mixin may start the CLI."""

    capabilities = AgentCapabilities(atif=True, reasoning_effort=True)
    options_model = DSHOptions
    DEFAULT_SETUP_TIMEOUT_SEC = 900.0

    @staticmethod
    def name() -> str:
        return "dsh"

    def __init__(self, *args, **kwargs):
        kwargs.setdefault("version", VERSION)
        super().__init__(*args, **kwargs)
        if not self.model_name or not self._parsed_model_name:
            raise ValueError("JailedDSH requires a model")
        self._profile = profile(self._parsed_model_name, self._get_env("DSH_BASE_URL") or "")
        self._key = self._get_env("DSH_GATEWAY_API_KEY")
        if not self._key:
            raise ValueError("Set DSH_GATEWAY_API_KEY in the host process")

    @classmethod
    def preflight(cls, kwargs=None, env=None):
        super().preflight(kwargs, env)
        values = {**os.environ, **(env or {})}
        profile("check", values.get("DSH_BASE_URL", ""))
        if not values.get("DSH_GATEWAY_API_KEY"):
            raise ValueError("Missing DSH_GATEWAY_API_KEY")
        if not Path(values.get("CLIMB_DSH_BUNDLE", "")).is_file():
            raise ValueError("Set CLIMB_DSH_BUNDLE to a prepared Linux archive")

    async def install(self, environment: BaseEnvironment) -> None:
        bundle = Path(os.environ["CLIMB_DSH_BUNDLE"])
        with bundle.open("rb") as f:
            checksum = file_digest(f, "sha256").hexdigest()
        archive = "/installed-agent/climb-dsh.tar.gz"
        await environment.upload_file(bundle, archive)
        await self.exec_as_root(environment, command=(
            f"set -eu; echo '{checksum}  {archive}' | sha256sum -c -; "
            f"mkdir -p {INSTALL} /root/.climb-dsh; "
            f"tar --no-same-owner -xzf {archive} -C {INSTALL}; "
            f'test "$({CLI} --version)" = {shlex.quote(VERSION)}'
        ))
        await environment.upload_file(Path(__file__).with_name("dsh_recorder.mjs"),
                                      f"{INSTALL}/recorder.mjs")
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8") as f:
            yaml.safe_dump(self._profile, f, sort_keys=False)
            f.flush()
            await environment.upload_file(f.name, PROFILE)

    async def run(self, instruction: str, environment: BaseEnvironment,
                  context: AgentContext) -> None:
        if not getattr(self, "_jail_wrapper", None):
            raise RuntimeError("DSH requires the co-resident jail")
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8") as f:
            f.write(self.render_instruction(instruction))
            f.flush()
            await environment.upload_file(f.name, INSTRUCTION)
        await self.exec_as_agent(environment, command=command(), env={
            "DSH_HOME": "/root/.climb-dsh",
            "DSH_GATEWAY_API_KEY": self._key,
            "CLIMB_DSH_LOGS": "/logs/agent",
            "DSH_TELEMETRY_MODE": "OFF",
        })

    def convert_trajectory(self, logs_dir: Path) -> Trajectory:
        return trajectory(logs_dir / EVENTS, self._parsed_model_name)

    def populate_context_post_run(self, context: AgentContext) -> None:
        # Harbor collects logs even after the CLI failed to start. Preserve
        # the primary exception and never invent a model reply in its place.
        path = self.logs_dir / EVENTS
        if not path.is_file():
            context.metadata = {"turn_end": "no_session"}
            return
        with path.open(encoding="utf-8") as stream:
            if not any(
                json.loads(line)["type"] == "assistant/message"
                for line in stream if line.endswith("\n")
            ):
                context.metadata = {"turn_end": "no_response"}
                return
        doc = self.convert_trajectory(self.logs_dir)
        (self.logs_dir / "trajectory.json").write_text(
            doc.model_dump_json(indent=2, exclude_none=True), encoding="utf-8"
        )
        context.n_input_tokens = doc.final_metrics.total_prompt_tokens
        context.n_cache_tokens = doc.final_metrics.total_cached_tokens
        context.n_output_tokens = doc.final_metrics.total_completion_tokens
        context.metadata = doc.extra
