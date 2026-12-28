"""Harbor Modal environment with verified downloads and redirected verifier waits.

Shared profiles load ClimbModalEnvironment through Harbor's environment plugin.
Campaigns can subclass it, or call download_file from their own download method.
Import this module only in the qualified Harbor/Modal environment.
"""
from __future__ import annotations

import asyncio
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import re
import shlex
import tempfile
from uuid import uuid4

import modal as modal_sdk
from harbor.environments.modal import ExecResult, ModalEnvironment, SSH_PORT, _cached_env_secret, _ModalDirect
from harbor.models.task.config import TaskOS
from harbor.utils.scripts import build_execution_command
from modal.exception import SandboxFilesystemFileTooLargeError

from .research_phase import runtime_options

CHUNK_BYTES = 256 * 1024 * 1024
TRANSFER_TIMEOUT_SEC = 3600.0
CLEANUP_RESERVE_SEC = 15.0
_HARBOR_SOURCE_SHA256 = {
    "harbor/environments/modal.py": "70a52379d6bba106f01761f4e804e032ccd9537368e02ffc7a61fb02b20e0296",
    "harbor/environments/base.py": "63720af66d32f5615111ee84b735bceae997d8030e686b91438a733624a9679a",
    "harbor/environments/compose_service_ops.py": "630064699f0c6b95e2fa07386a5109098d4b5c7dd5886b95112537aeff92eb27",
    "harbor/environments/tar_transfer.py": "f218f700dc82cbef3a372d42b13c84d8c5048e9baf66bdc591339d85ff09bfbc",
    "harbor/trial/artifact_handler.py": "149fd26c17da2ba2ecad6725b451e09c89e1860a224323d0156394c74727551d",
}
_MODAL_FILESYSTEM_SOURCES = {
    "1.6.1": ("sandbox_fs.py", "af7cc351aa3028b6c367d155445a102a3657b7c97f829b1321de401d8cb0661c"),
    "1.6.3": ("sandbox/_filesystem.py", "19d90c3556a13e95297ee634e07c165b06723080f76dcbadecf1d7356388a588"),
}
_VERIFIER_WAIT_SOURCES = {
    "harbor/verifier/verifier.py": "fc5d9fc6d27ac6eca57a3504f6853e094b0c50f4d965708e72d9c237ad30da34",
    "harbor/utils/scripts.py": "494313097da228db23d81e267b537894f8aa61bf500f7c6ef96552322ec87660",
    "harbor/trial/trial.py": "d6ab11b45f5d90d5cb898c5eaf1fb5aec113860c041f35034109ad464939ca96",
    "modal/container_process.py": "18927ae88b35d6b559105a9fcb52e607e3e9427e4a1dc09927dfaadec2755fc1",
    "modal/sandbox/_task_command_router_client.py": "b5afc8d84b15aee124444f5809a0879ece2809bfe1b73eda4087f4652a76c07d",
}
REDIRECTED_VERIFIER_COMMAND = build_execution_command(
    "/tests/test.sh", stdout_path="/logs/verifier/test-stdout.txt", task_os=TaskOS.LINUX,
)


def _qualify_sources() -> dict:
    """Reject unqualified SDK versions/bytes before any environment is started."""
    modal_version = version("modal")
    if version("harbor") != "0.25.0" or modal_version not in _MODAL_FILESYSTEM_SOURCES:
        raise RuntimeError("Requires Harbor 0.25.0 and Modal 1.6.1 or 1.6.3")
    import harbor.environments.modal as harbor_modal
    harbor_root = Path(harbor_modal.__file__).resolve().parents[1]
    modal_root = Path(modal_sdk.__file__).resolve().parent
    filesystem, filesystem_sha = _MODAL_FILESYSTEM_SOURCES[modal_version]
    expected = {**_HARBOR_SOURCE_SHA256, "modal/" + filesystem: filesystem_sha,
                "modal/_utils/sandbox_fs_utils.py": "aec7e8d6e0db552a22636d571110f3b26a7e0c02dc36694f7c9ea39ffda9e53d"}
    if modal_version == "1.6.3":
        expected.update(_VERIFIER_WAIT_SOURCES)
    for relative, digest in expected.items():
        package, name = relative.split("/", 1)
        path = (harbor_root if package == "harbor" else modal_root) / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise RuntimeError("Modal transport source binding changed: " + relative)
    return {"adapter_revision": 3, "harbor_version": "0.25.0", "modal_version": modal_version,
            "source_sha256": expected, "chunk_bytes": CHUNK_BYTES,
            "overall_timeout_sec": TRANSFER_TIMEOUT_SEC, "cleanup_reserve_sec": CLEANUP_RESERVE_SEC}

# One runtime-owned command, independent of each task's scientific code.
GUEST = r'''
import hashlib, json, os, pathlib, stat, sys
operation, source, scratch, nonce = sys.argv[1:5]
root = pathlib.Path(scratch)
part, marker = root / 'part', root / 'owner'
def identity(info):
    if not stat.S_ISREG(info.st_mode):
        raise RuntimeError('Download source is not a regular file')
    return {name: getattr(info, name) for name in
            ('st_dev', 'st_ino', 'st_size', 'st_mtime_ns', 'st_ctime_ns')}
def owned():
    if not stat.S_ISDIR(root.lstat().st_mode) or marker.is_symlink() or marker.read_text() != nonce:
        raise RuntimeError('Transfer scratch ownership changed')
if operation == 'cleanup':
    if root.exists() or root.is_symlink():
        owned()
        part.unlink(missing_ok=True)
        marker.unlink()
        root.rmdir()
    result = {'cleanup': 'complete'}
elif operation == 'prepare':
    current = identity(os.stat(source))
    os.mkdir(root, 0o700)
    with marker.open('x') as output:
        output.write(nonce)
    result = {'source_identity': current}
else:
    owned()
    expected = json.loads(sys.argv[5])
    if identity(os.stat(source)) != expected:
        raise RuntimeError('Download source changed')
    digest = hashlib.sha256()
    with open(source, 'rb', buffering=0) as input_file:
        if identity(os.fstat(input_file.fileno())) != expected:
            raise RuntimeError('Download source changed while opening')
        if operation == 'part':
            offset, length = map(int, sys.argv[6:8])
            if offset < 0 or length <= 0 or offset + length > expected['st_size']:
                raise RuntimeError('Invalid download range')
            input_file.seek(offset)
            part.unlink(missing_ok=True)
            with part.open('xb') as output:
                remaining = length
                while remaining:
                    block = input_file.read(min(1048576, remaining))
                    if not block:
                        raise RuntimeError('Download range ended early')
                    output.write(block)
                    digest.update(block)
                    remaining -= len(block)
            result = {'offset': offset, 'bytes': length, 'sha256': digest.hexdigest()}
        elif operation == 'final':
            for block in iter(lambda: input_file.read(1048576), b''):
                digest.update(block)
            result = {'bytes': expected['st_size'], 'sha256': digest.hexdigest()}
        else:
            raise RuntimeError('Unknown download operation')
        if identity(os.fstat(input_file.fileno())) != expected or identity(os.stat(source)) != expected:
            raise RuntimeError('Download source changed during read')
print(json.dumps(result, sort_keys=True))
'''


async def _guest(environment: ModalEnvironment, operation: str, source: str, scratch: str, nonce: str,
                 deadline: float, *arguments: object) -> dict:
    remaining = deadline - asyncio.get_running_loop().time()
    if remaining <= 0:
        raise TimeoutError("Artifact transfer deadline exhausted")
    command = shlex.join(["python3", "-I", "-B", "-c", GUEST, operation, source,
                          scratch, nonce, *(str(value) for value in arguments)])
    async with asyncio.timeout_at(deadline):
        result = await environment._sdk_exec(command, timeout_sec=min(600, math.ceil(remaining)))
    if result.return_code != 0:
        # Never include guest stderr or arbitrary exception text in a receipt.
        raise RuntimeError("Artifact transfer guest operation failed: " + operation)
    return json.loads(result.stdout)


def _write_receipt(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    try:
        temporary.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


async def _chunked_download(environment: ModalEnvironment, source: str, target: Path,
                            work_deadline: float, overall_deadline: float) -> None:
    nonce = uuid4().hex
    scratch = "/tmp/.hb-file-chunks-" + nonce
    receipt_path = environment.trial_paths.trial_dir / "artifact-transfers" / (nonce + ".json")
    record = {"adapter_revision": 3, "operation": "download_after_native_file_too_large",
              "source": source, "target": str(target), "remote_scratch": scratch,
              "chunk_bytes": CHUNK_BYTES, "overall_deadline_monotonic": overall_deadline,
              "stage": "prepared", "chunks": [], "remote_download_performed": False,
              "prepare_acknowledged": False, "target_published": False,
              "scientific_commands_executed": 0, "model_calls": 0}
    _write_receipt(receipt_path, record)
    target.parent.mkdir(parents=True, exist_ok=True)
    failure = None
    with tempfile.TemporaryDirectory(prefix=".hb-file-chunks-", dir=target.parent) as local:
        partial, chunk = Path(local) / "assembled.partial", Path(local) / "part"
        try:
            async with asyncio.timeout_at(work_deadline):
                prepared = await _guest(environment, "prepare", source, scratch, nonce, work_deadline)
                record["prepare_acknowledged"] = True
                expected = prepared["source_identity"]
                size = expected["st_size"]
                if not isinstance(size, int) or size <= 0:
                    raise ValueError("Oversized download has an invalid source size")
                record.update(source_identity=expected, stage="downloading")
                _write_receipt(receipt_path, record)
                digest = hashlib.sha256()
                with partial.open("xb") as output:
                    for offset in range(0, size, CHUNK_BYTES):
                        length = min(CHUNK_BYTES, size - offset)
                        proof = await _guest(environment, "part", source, scratch, nonce, work_deadline,
                                             json.dumps(expected), offset, length)
                        if proof.get("offset") != offset or proof.get("bytes") != length:
                            raise ValueError("Artifact transfer range identity differs")
                        # Call the native method directly: its two read retries stay
                        # within this transfer's existing absolute deadline.
                        record["remote_download_performed"] = True
                        await ModalEnvironment._sdk_download_file(environment, scratch + "/part", chunk)
                        if chunk.stat().st_size != length:
                            raise ValueError("Artifact transfer chunk size differs")
                        chunk_digest = hashlib.sha256()
                        with chunk.open("rb") as input_file:
                            for block in iter(lambda: input_file.read(1048576), b""):
                                if asyncio.get_running_loop().time() >= work_deadline:
                                    raise TimeoutError("Artifact transfer deadline exhausted")
                                chunk_digest.update(block)
                                digest.update(block)
                                output.write(block)
                        if chunk_digest.hexdigest() != proof.get("sha256"):
                            raise ValueError("Artifact transfer chunk digest differs")
                        chunk.unlink()
                        record["chunks"].append(proof)
                        _write_receipt(receipt_path, record)
                final = await _guest(environment, "final", source, scratch, nonce, work_deadline,
                                     json.dumps(expected))
                if final.get("bytes") != partial.stat().st_size or final.get("sha256") != digest.hexdigest():
                    raise ValueError("Artifact transfer full-file digest or size differs")
                record.update(bytes=final["bytes"], sha256=final["sha256"], source_unchanged=True)
        except BaseException as exc:
            failure = exc
        try:
            cleanup_deadline = min(overall_deadline, asyncio.get_running_loop().time() + CLEANUP_RESERVE_SEC)
            await _guest(environment, "cleanup", source, scratch, nonce, cleanup_deadline)
            record["remote_cleanup"] = ("complete" if record["prepare_acknowledged"]
                                        else "best_effort_unconfirmed")
        except BaseException as exc:
            record["remote_cleanup"] = "failed"
            record["cleanup_error_type"] = type(exc).__name__
            if failure is None:
                failure = exc
        if failure is None:
            # The native SDK also publishes only after a complete remote read.
            try:
                partial.replace(target)
            except BaseException as exc:
                failure = exc
            else:
                record.update(stage="completed", target_published=True)
        if failure is not None:
            record.update(stage="cancelled" if isinstance(failure, asyncio.CancelledError) else "failed",
                          error_type=type(failure).__name__)
        try:
            _write_receipt(receipt_path, record)
        except Exception:
            if failure is None:
                raise
            environment.logger.warning("Artifact transfer receipt update failed; preserving original error")
        if failure is not None:
            raise failure


async def download_file(environment: ModalEnvironment, source_path: str, target_path: Path | str) -> None:
    """Use the native read, falling back only after its typed FileTooLarge error.

    One deadline covers all read attempts. Before publication, errors preserve
    an existing target. A final receipt write error propagates after publication.
    """
    overall_deadline = asyncio.get_running_loop().time() + TRANSFER_TIMEOUT_SEC
    work_deadline = overall_deadline - CLEANUP_RESERVE_SEC
    async with asyncio.timeout_at(overall_deadline):
        try:
            async with asyncio.timeout_at(work_deadline):
                await ModalEnvironment._sdk_download_file(environment, source_path, target_path)
            return
        except SandboxFilesystemFileTooLargeError:
            await _chunked_download(environment, source_path, Path(target_path),
                                    work_deadline, overall_deadline)


TRANSPORT_BINDING = _qualify_sources()


class _GHCRPullDirect(_ModalDirect):
    """Import the pinned image with a scoped, ephemeral registry secret."""

    async def start(self, force_build: bool) -> None:
        env = self._env
        image = env.task_env_config.docker_image
        if force_build or not re.fullmatch(r"ghcr\.io/[a-z0-9._/-]+@sha256:[a-f0-9]{64}", image or ""):
            raise ValueError("GHCR pull credentials require a digest-pinned ghcr.io image")
        username = os.environ.get("GHCR_PULL_USERNAME")
        token = os.environ.get("GHCR_PULL_TOKEN")
        if not username or not token:
            raise ValueError("Set GHCR_PULL_USERNAME and GHCR_PULL_TOKEN in the Harbor shell")
        registry_secret = modal_sdk.Secret.from_dict({
            "REGISTRY_USERNAME": username,
            "REGISTRY_PASSWORD": token,
        })
        env._image = modal_sdk.Image.from_registry(image, secret=registry_secret)
        env._app = await modal_sdk.App.lookup.aio(env._app_name, create_if_missing=True)
        # Use the same sandbox initialization as the pinned Harbor direct strategy.
        env._sandbox = await env._create_sandbox(
            entrypoint=env._kwargs.get("keepalive", ["sh", "-c", "sleep infinity"]),
            experimental_options={"vm_runtime": True} if env._vm_runtime_enabled else None,
        )
        if env.task_env_config.workdir:
            await env._sdk_exec(f"mkdir -p {shlex.quote(env.task_env_config.workdir)}")
        await env.ensure_dirs(env._mount_targets(writable_only=True))
        await env._upload_environment_dir_after_start()


class ClimbModalEnvironment(ModalEnvironment):
    """Native Modal lifecycle with verified downloads and redirected verifier waits."""

    def __init__(self, environment_dir: Path, *args, ghcr_pull_from_env: bool = False, **kwargs):
        options = runtime_options(environment_dir)
        self._task_vm = options.get("modal_vm_runtime", False)
        self._research_budget = options.get("research_budget", False)
        if self._task_vm:
            kwargs["modal_vm_runtime"] = True
            for key in ("cpu_enforcement_policy", "memory_enforcement_policy"):
                if kwargs.get(key, "auto") not in ("auto", "guarantee"):
                    raise ValueError("This task requires its declared CPU and memory guarantees")
                kwargs[key] = "guarantee"
        super().__init__(environment_dir, *args, **kwargs)
        if self._task_vm and (
            self._compose_mode or self.os != TaskOS.LINUX or self._effective_gpus
            or not self.task_env_config.cpus or not self.task_env_config.memory_mb
            or self._effective_cpus != self.task_env_config.cpus
            or self._effective_memory_mb != self.task_env_config.memory_mb
        ):
            raise ValueError("The declared VM requires a direct Linux sandbox with the task's CPU and memory")
        self._start_request_time: float | None = None
        self._vm_create_requested = False
        self._vm_create_unconfirmed = False
        self._research_watchdog: asyncio.Task | None = None
        self._research_stop_lock = asyncio.Lock()
        if ghcr_pull_from_env:
            if self._registry_secret or self.os != TaskOS.LINUX or not isinstance(self._strategy, _ModalDirect):
                raise ValueError("GHCR pull credentials require the direct Linux strategy with no named registry secret")
            self._strategy = _GHCRPullDirect(self)

    async def _create_sandbox(self, *, entrypoint=None, block_network=None, experimental_options=None):
        if not self._task_vm:
            return await super()._create_sandbox(
                entrypoint=entrypoint, block_network=block_network, experimental_options=experimental_options,
            )
        # Modal 1.6.x has a typed runtime field. The 0.25.0 direct strategy
        # passes an experimental string option, which is a different wire field.
        if experimental_options != {"vm_runtime": True}:
            raise ValueError("The direct VM creation request is missing its runtime declaration")
        if self._vm_create_requested:
            raise RuntimeError("The trial already requested its VM")
        network = {}
        if block_network is None:
            block_network = self._network_disabled
        if self._dynamic_network:
            block_network = False
            network.update(self._dynamic_network_kwargs(self.network_policy))
        elif self._network_is_allowlist:
            network.update(self._allowlist_network_kwargs(self.network_policy))
        if self.stream_enabled:
            network["unencrypted_ports"] = [SSH_PORT]
        # A create response can be lost after allocation. Use one named create.
        self._vm_create_requested = True
        self._vm_create_unconfirmed = True
        sandbox = await modal_sdk.Sandbox.create.aio(
            *(entrypoint or ()), app=self._app, image=self._image, name=self.session_id,
            runtime="vm", cpu=self._cpu_config(), memory=self._memory_config(),
            timeout=self._sandbox_timeout, idle_timeout=self._sandbox_idle_timeout,
            region=self._kwargs.get("region"), tags=self._sandbox_labels(),
            block_network=block_network, secrets=self._secrets_config(), volumes=self._volumes_config(),
            **network,
        )
        self._vm_create_unconfirmed = False
        self._sandbox_termination_requested = False
        return sandbox

    async def start(self, force_build: bool) -> None:
        self._start_request_time = asyncio.get_running_loop().time()
        await super().start(force_build)

    def begin_research_window(self, total_seconds: int) -> None:
        if self._research_watchdog is not None:
            raise RuntimeError("This sandbox already started a research window")
        now = asyncio.get_running_loop().time()
        if (self._start_request_time is None
            or now + total_seconds + 120 > self._start_request_time + self._sandbox_timeout):
            raise RuntimeError("The sandbox has insufficient time for research and final verification")
        self._research_watchdog = asyncio.create_task(self._expire_research_window(total_seconds))

    async def _expire_research_window(self, seconds: int) -> None:
        await asyncio.sleep(seconds)
        try:
            await self.stop(delete=True)
        except Exception:
            self.logger.exception("Research deadline reached with sandbox termination unconfirmed")

    async def stop(self, delete: bool) -> None:
        if not self._research_budget or not delete:
            return await super().stop(delete)
        async with self._research_stop_lock:
            if self._vm_create_unconfirmed:
                raise RuntimeError(f"VM creation for {self.session_id!r} returned no confirmed handle")
            if self._sandbox is not None:
                # The native teardown logs transport errors and releases its
                # handle. Retain this trial's handle until its exit is proven.
                self._sandbox_termination_requested = True
                async with asyncio.timeout(110):
                    code = await self._sandbox.terminate.aio(wait=True)
                if type(code) is not int:
                    raise RuntimeError("The research sandbox returned no terminal exit code")
                self._sandbox = self._app = self._image = self._stream_handle = None
            if self._research_watchdog is not None and self._research_watchdog is not asyncio.current_task():
                self._research_watchdog.cancel()
                await asyncio.gather(self._research_watchdog, return_exceptions=True)

    async def _sdk_exec(
        self,
        command: str,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_sec: int | None = None,
        shell: str = "bash",
        login: bool = False,
    ) -> ExecResult:
        if (TRANSPORT_BINDING["modal_version"] != "1.6.3"
                or self.os != TaskOS.LINUX or self._compose_mode or self._vm_runtime_enabled
                or command != REDIRECTED_VERIFIER_COMMAND or shell != "bash" or login):
            return await super()._sdk_exec(
                command, cwd=cwd, env=env, timeout_sec=timeout_sec, shell=shell, login=login,
            )

        env = self._merge_env(env)
        if not self._sandbox:
            raise RuntimeError("Sandbox not found. Please start the environment first.")
        try:
            process = await self._sandbox.exec.aio(
                shell, "-lc" if login else "-c", command, workdir=cwd,
                secrets=[_cached_env_secret(env)] if env else [], timeout=timeout_sec,
            )
            # Both streams are redirected. Harbor's existing outer verifier timeout
            # and cancellation enclose the native wait and completed pipe reads.
            return_code = await process.wait.aio()
            stdout = await process.stdout.read.aio()
            stderr = await process.stderr.read.aio()
        except Exception as exc:
            await self._raise_if_unexpected_exit_137(cause=exc)
            raise
        return ExecResult(stdout=stdout, stderr=stderr, return_code=return_code)

    async def _sdk_download_file(self, source_path: str, target_path: Path | str) -> None:
        await download_file(self, source_path, target_path)
