"""Pinned native Codex transport; the Harbor jail and physical evaluator stay unchanged."""
from __future__ import annotations

import shlex
import tempfile
from pathlib import Path, PurePosixPath

from climb_bench.harness import JailedCodex
from cleanup import cancellation_safe

MODEL = "gpt-6.1-sol"
VERSION = "0.163.0"
PACKAGE_URL = "https://registry.npmjs.org/@openai/codex/-/codex-0.163.0-linux-x64.tgz"
PACKAGE_SHA512 = "uwRaOsrYogLQhcxAM/GoeWrw0QIWEMRo7c9gM8sKAviVkZQHlu9kRLJ5PkufbV+ABGjyZgIwiFdJ0LCJ0N6e8w=="

# Run only inside the new Modal sandbox. Install the complete official runtime,
# not a new system Python, Node, apt package set, or any task dependency.
INSTALL_PROGRAM = r'''
import base64, hashlib, json, os, subprocess, sys, tarfile, tempfile, urllib.request
from pathlib import Path
url, expected, version = sys.argv[1:]
target = Path('/usr/local/bin/codex')
runtime = Path('/opt/task_native_codex')
vendor = 'vendor/x86_64-unknown-linux-musl/'
members = {
    'README.md',
    'package.json',
    'vendor/x86_64-unknown-linux-musl/bin/codex',
    'vendor/x86_64-unknown-linux-musl/bin/codex-code-mode-host',
    'vendor/x86_64-unknown-linux-musl/codex-package.json',
    'vendor/x86_64-unknown-linux-musl/codex-path/rg',
    'vendor/x86_64-unknown-linux-musl/codex-resources/bwrap',
    'vendor/x86_64-unknown-linux-musl/codex-resources/voice/NOTICE.md',
    'vendor/x86_64-unknown-linux-musl/codex-resources/voice/bin/codex-voice-host',
    'vendor/x86_64-unknown-linux-musl/codex-resources/voice/lib/gstreamer-1.0/libgstapp.so',
    'vendor/x86_64-unknown-linux-musl/codex-resources/voice/lib/gstreamer-1.0/libgstaudioconvert.so',
    'vendor/x86_64-unknown-linux-musl/codex-resources/voice/lib/gstreamer-1.0/libgstaudioresample.so',
    'vendor/x86_64-unknown-linux-musl/codex-resources/voice/lib/gstreamer-1.0/libgstcoreelements.so',
    'vendor/x86_64-unknown-linux-musl/codex-resources/voice/lib/gstreamer-1.0/libgstopus.so',
    'vendor/x86_64-unknown-linux-musl/codex-resources/voice/lib/gstreamer-1.0/libgstrtp.so',
    'vendor/x86_64-unknown-linux-musl/codex-resources/voice/lib/gstreamer-1.0/libgstrtpmanager.so',
    'vendor/x86_64-unknown-linux-musl/codex-resources/voice/lib/libffi.so.8',
    'vendor/x86_64-unknown-linux-musl/codex-resources/voice/lib/libgio-2.0.so.0',
    'vendor/x86_64-unknown-linux-musl/codex-resources/voice/lib/libglib-2.0.so.0',
    'vendor/x86_64-unknown-linux-musl/codex-resources/voice/lib/libgmodule-2.0.so.0',
    'vendor/x86_64-unknown-linux-musl/codex-resources/voice/lib/libgobject-2.0.so.0',
    'vendor/x86_64-unknown-linux-musl/codex-resources/voice/lib/libgstallocators-1.0.so.0',
    'vendor/x86_64-unknown-linux-musl/codex-resources/voice/lib/libgstapp-1.0.so.0',
    'vendor/x86_64-unknown-linux-musl/codex-resources/voice/lib/libgstaudio-1.0.so.0',
    'vendor/x86_64-unknown-linux-musl/codex-resources/voice/lib/libgstbase-1.0.so.0',
    'vendor/x86_64-unknown-linux-musl/codex-resources/voice/lib/libgstnet-1.0.so.0',
    'vendor/x86_64-unknown-linux-musl/codex-resources/voice/lib/libgstpbutils-1.0.so.0',
    'vendor/x86_64-unknown-linux-musl/codex-resources/voice/lib/libgstreamer-1.0.so.0',
    'vendor/x86_64-unknown-linux-musl/codex-resources/voice/lib/libgstrtp-1.0.so.0',
    'vendor/x86_64-unknown-linux-musl/codex-resources/voice/lib/libgsttag-1.0.so.0',
    'vendor/x86_64-unknown-linux-musl/codex-resources/voice/lib/libgstvideo-1.0.so.0',
    'vendor/x86_64-unknown-linux-musl/codex-resources/voice/lib/libintl.so.8',
    'vendor/x86_64-unknown-linux-musl/codex-resources/voice/lib/libopus.so.0',
    'vendor/x86_64-unknown-linux-musl/codex-resources/voice/lib/libpcre2-8.so.0',
    'vendor/x86_64-unknown-linux-musl/codex-resources/voice/lib/libz.so.1',
    'vendor/x86_64-unknown-linux-musl/codex-resources/voice/licenses/LGPL-2.1.txt',
    'vendor/x86_64-unknown-linux-musl/codex-resources/voice/licenses/Opus.txt',
    'vendor/x86_64-unknown-linux-musl/codex-resources/voice/licenses/PCRE2.md',
    'vendor/x86_64-unknown-linux-musl/codex-resources/voice/licenses/libffi.txt',
    'vendor/x86_64-unknown-linux-musl/codex-resources/voice/licenses/proxy-libintl.txt',
    'vendor/x86_64-unknown-linux-musl/codex-resources/voice/licenses/sljit.txt',
    'vendor/x86_64-unknown-linux-musl/codex-resources/voice/licenses/zlib.txt',
    'vendor/x86_64-unknown-linux-musl/codex-resources/voice/manifest.json',
    'vendor/x86_64-unknown-linux-musl/codex-resources/voice/runtime.json',
    'vendor/x86_64-unknown-linux-musl/codex-resources/voice/sources.json',
}
if target.exists() or target.is_symlink() or runtime.exists() or runtime.is_symlink():
    raise RuntimeError('native Codex installation requires a fresh runtime path')
else:
    with tempfile.TemporaryDirectory(prefix='task-sol-install-') as temporary:
        archive = Path(temporary) / 'codex.tgz'
        digest, size = hashlib.sha512(), 0
        with urllib.request.urlopen(url, timeout=60) as response, archive.open('xb') as output:
            while data := response.read(1024**2):
                size += len(data)
                if size > 256 * 1024**2:
                    raise RuntimeError('Codex package exceeds download cap')
                digest.update(data)
                output.write(data)
        if base64.b64encode(digest.digest()).decode() != expected:
            raise RuntimeError('Codex npm package integrity mismatch')
        with tarfile.open(archive, 'r:gz') as package:
            if (len(package.getmembers()) != len(members) or
                {m.name for m in package.getmembers()} != {'package/' + name for name in members}):
                raise RuntimeError('unexpected Codex runtime file map')
            runtime.mkdir(mode=0o755)
            for name in sorted(members):
                member = package.getmember('package/' + name)
                if not member.isfile() or member.size > 512 * 1024**2:
                    raise RuntimeError('invalid Codex runtime member')
                destination = runtime / name
                destination.parent.mkdir(parents=True, exist_ok=True)
                with package.extractfile(member) as source, destination.open('xb') as output:
                    while data := source.read(1024**2):
                        output.write(data)
                destination.chmod(0o755 if member.mode & 0o111 else 0o644)
        target.symlink_to(runtime / vendor / 'bin/codex')
got = subprocess.run([str(target), '--version'], capture_output=True, text=True, check=True, timeout=10)
if got.stdout.strip() != 'codex-cli ' + version:
    raise RuntimeError('native Codex version mismatch')
if not target.resolve().with_name('codex-code-mode-host').is_file():
    raise RuntimeError('Code Mode companion binary is missing')
digest = hashlib.sha256()
with target.open('rb') as binary:
    while data := binary.read(1024**2):
        digest.update(data)
print(json.dumps({'version': got.stdout.strip(), 'binary_sha256': digest.hexdigest(),
                  'binary_bytes': target.stat().st_size, 'package_integrity_sha512': expected,
                  'complete_runtime_files': len(members), 'code_mode_host_present': True}))
'''


class OAuthSolCodex(JailedCodex):
    """Use the requested route/effort and file-backed native stdin in one Harbor trial."""

    # Native helper aliases require a home outside /tmp. This fresh directory
    # uses the existing /root jail bind. Harbor stages only the selected auth
    # cache; host configuration and conversation history are not copied.
    _REMOTE_CODEX_HOME = PurePosixPath("/root/.local/share/task-codex-home")

    def __init__(self, *args, **kwargs):
        extra = dict(kwargs.get("extra_env") or {})
        if set(extra) - {"TASK_AGENT_TIMEOUT_SEC", "CODEX_AUTH_JSON_PATH"}:
            raise ValueError("OAuth profile accepts only its auth path and research deadline in extra_env")
        super().__init__(*args, **kwargs)
        if self.model_name != MODEL or self._version != VERSION:
            raise ValueError("This adapter requires gpt-6.1-sol and the pinned Codex version")
        self._instruction = None

    def build_cli_flags(self) -> str:
        flags = super().build_cli_flags()
        if "model_reasoning_effort=max" not in shlex.split(flags):
            raise ValueError("This experiment requires explicit max reasoning, with no fallback")
        flags += (
            " --ignore-user-config"
            " -c 'model_provider=\"openai\"'"
            " -c 'forced_login_method=\"chatgpt\"'"
            " -c 'cli_auth_credentials_store=\"file\"'"
            " -c features.unbounded_connection_retries=false"
            " -c features.enable_request_compression=false"
            " -c features.code_mode_host=true"
        )
        return flags

    def _get_env(self, key):
        if key in {"OPENAI_API_KEY", "OPENAI_BASE_URL", "CODEX_API_KEY", "CODEX_FORCE_AUTH_JSON"}:
            return None
        return super()._get_env(key)

    def _resolve_auth_json_path(self):
        selected = self._get_env("CODEX_AUTH_JSON_PATH")
        if not selected or not Path(selected).is_file():
            raise ValueError("OAuth profile requires an explicit CODEX_AUTH_JSON_PATH file")
        return Path(selected)

    async def install(self, environment) -> None:
        await self.exec_as_root(environment, command=shlex.join([
            "/usr/bin/python3", "-I", "-B", "-c", INSTALL_PROGRAM,
            PACKAGE_URL, PACKAGE_SHA512, VERSION,
        ]), timeout_sec=300)

    async def run(self, instruction, environment, context) -> None:
        self._instruction = instruction
        try:
            await super().run(instruction, environment, context)
        finally:
            self._instruction = None
            # Covers upload, ownership and setup failures before Harbor's own finally.
            await cancellation_safe(self.exec_as_root(
                environment,
                command="rm -rf -- " + shlex.join([
                    self._REMOTE_CODEX_SECRETS_DIR.as_posix(),
                    self._REMOTE_CODEX_HOME.as_posix(),
                ]), timeout_sec=30,
            ))

    async def exec_as_agent(self, environment, command, env=None, cwd=None, timeout_sec=None):
        remote_auth = (self._REMOTE_CODEX_SECRETS_DIR / "auth.json").as_posix()
        if command.startswith("ln -sf " + shlex.quote(remote_auth) + " "):
            command = "chmod 600 " + shlex.quote(remote_auth) + " && " + command
        if self._jail_wrapper and self._JAIL_MAIN_MARKER in command:
            if self._instruction is None:
                raise RuntimeError("native instruction was not staged")
            suffix = f"-- {shlex.quote(self._instruction)} 2>&1 </dev/null | tee /logs/agent/codex.txt"
            if not command.endswith(suffix):
                raise RuntimeError("Harbor Codex command changed; refusing argv prompt transport")
            with tempfile.NamedTemporaryFile() as prompt:
                prompt.write(self._instruction.encode())
                prompt.flush()
                await environment.upload_file(prompt.name, "/logs/agent/task-input.txt")
            command = command[:-len(suffix)] + "-- - 2>&1 < /logs/agent/task-input.txt | tee /logs/agent/codex.txt"
        return await super().exec_as_agent(environment, command, env=env, cwd=cwd, timeout_sec=timeout_sec)

    async def _exec(self, environment, command, user=None, env=None, cwd=None, timeout_sec=None):
        # Outside the jail/resume shell so every resumed segment inherits this.
        command = (
            "umask 077; unset OPENAI_API_KEY OPENAI_BASE_URL OPENAI_API_BASE CODEX_API_KEY CHATGPT_BASE_URL; "
            + command
        )
        return await super()._exec(environment, command, user=user, env=env,
                                   cwd=cwd, timeout_sec=timeout_sec)
