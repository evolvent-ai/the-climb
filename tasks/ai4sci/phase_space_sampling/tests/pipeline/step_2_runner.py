"""Step 2 - protocol runner. Executes; never scores.

train_reproduce has three candidate-code executions, all routed through the shared
jail helper ``/opt/task_infra/candidate_exec.py`` (TASK_INFRA_DIR importlib-load -
the house pattern; tests/ implements no sandboxing of its own):

  * :func:`run_train`    - verify.py only. Retrains from the clean source copy
    produced by step_1 with the nominal 2 h budget. The jail binds the installed
    candidate venv and additionally the matrix-element library (Pepper).
  * :func:`run_sample`   - both entrypoints (invoked twice with independent
    random seeds sharing the sampling wall). Mounts the validated, read-only
    staged checkpoint and ``/app/.venv`` with an otherwise EMPTY ``/opt`` so
    Pepper does not exist while proposing.
  * :func:`run_log_prob` - both entrypoints. Evaluates ``sampler.log_prob(y, h)``
    on per-event shuffled queries in a separate Pepper-free jail mounting only
    the staged checkpoint and the query archive read-only.

Every phase runs in its own fresh writable ``output_dir`` with ``private_shm=True``
so candidate invocations cannot carry state across phases via shared directories
or ``/dev/shm``. Before any sampling or log-prob call, :func:`stage_checkpoint`
copies the checkpoint without following links, rejecting symlinks, hardlinks,
non-regular files, ELF binaries, shared/static libraries, Pepper process-data
tables, and directories exceeding 2,000 files or 1 GiB.

Everything budget-shaped comes from the grader, never from the submission: the
wall, the seeds, the sample size and every path.
"""
from __future__ import annotations

import importlib.util
import os
import shutil
import stat
import subprocess
import time

import yaml

_CANDIDATE_EXEC = os.path.join(os.environ.get("TASK_INFRA_DIR", "/opt/task_infra"), "candidate_exec.py")
_VENV = os.environ.get("TASK_PREBUILT_VENV", "/app/.venv")
_PEPPER_DIR = "/opt/task/pepper"

MAX_CHECKPOINT_FILES = 2000
MAX_CHECKPOINT_BYTES = 1024 ** 3  # 1 GiB
_COPY_CHUNK = 1024 * 1024
_ELF_MAGIC = b"\x7fELF"
_FORBIDDEN_EXACT_NAMES = frozenset({
    "2j.csv", "3j.csv", "4j.csv", "5j.csv", "6j.csv", "lhapdf.conf",
})
_FORBIDDEN_SUFFIXES = (".so", ".a", ".o", ".dll", ".dylib", ".lhapdf")


def _load_candidate_exec():
    spec = importlib.util.spec_from_file_location("task_candidate_exec", _CANDIDATE_EXEC)
    if spec is None or spec.loader is None:
        raise OSError(f"candidate executor unavailable at {_CANDIDATE_EXEC}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _python() -> str:
    for name in ("python", "python3"):
        cand = os.path.join(_VENV, "bin", name)
        if os.path.isfile(cand) or os.path.islink(cand):
            return cand
    raise OSError(f"candidate interpreter missing under {_VENV}")


def _is_within(path: str, base: str) -> bool:
    ap = os.path.abspath(path)
    ab = os.path.abspath(base)
    return ap == ab or ap.startswith(ab + os.sep)


def rmtree_ro(path: str) -> None:
    """Remove a directory tree that may contain read-only (0o555/0o444) entries."""
    if not os.path.lexists(path):
        return
    if os.path.islink(path) or not os.path.isdir(path):
        try:
            os.unlink(path)
        except OSError:
            pass
        return
    for root, dirs, files in os.walk(path, topdown=True, followlinks=False):
        try:
            os.chmod(root, 0o700)
        except OSError:
            pass
        for name in dirs:
            dp = os.path.join(root, name)
            if not os.path.islink(dp):
                try:
                    os.chmod(dp, 0o700)
                except OSError:
                    pass
        for name in files:
            fp = os.path.join(root, name)
            if not os.path.islink(fp):
                try:
                    os.chmod(fp, 0o600)
                except OSError:
                    pass
    shutil.rmtree(path, ignore_errors=True)


def _forbidden_checkpoint_name(name: str) -> str | None:
    low = name.lower()
    if low in _FORBIDDEN_EXACT_NAMES:
        return f"forbidden Pepper/LHAPDF data file: {name}"
    if ".so." in low or low.endswith(_FORBIDDEN_SUFFIXES):
        return f"forbidden binary/library file: {name}"
    if low.startswith(("colorfactor_", "colourfactor_")) and low.endswith(".dat"):
        return f"forbidden colour-factor table: {name}"
    if low.startswith("nnpdf") and low.endswith((".dat", ".info")):
        return f"forbidden LHAPDF grid file: {name}"
    return None


def stage_checkpoint(
    src: str,
    dst: str,
    *,
    max_files: int = MAX_CHECKPOINT_FILES,
    max_bytes: int = MAX_CHECKPOINT_BYTES,
) -> dict:
    """Copy a candidate checkpoint into a read-only directory without following links.

    Returns ``{ok, reason, n_files, total_bytes}``. Rejects symlinks, hardlinks
    (``st_nlink != 1``), non-regular files, ELF binaries (``\\x7fELF`` magic),
    ``.so``/``.so.*``/``.a``/``.o`` libraries, Pepper/LHAPDF process-data files,
    empty checkpoints, and trees exceeding ``max_files`` or ``max_bytes``.
    Copied files are set to ``0o444`` and directories to ``0o555``.
    """
    out = {"ok": False, "reason": "", "n_files": 0, "total_bytes": 0}
    src_abs = os.path.abspath(src)
    dst_abs = os.path.abspath(dst)
    try:
        src_st = os.lstat(src_abs)
    except OSError:
        out["reason"] = "checkpoint_missing"
        return out
    if stat.S_ISLNK(src_st.st_mode) or not stat.S_ISDIR(src_st.st_mode):
        out["reason"] = "checkpoint_unsafe_root"
        return out
    if os.path.lexists(dst_abs):
        out["reason"] = "checkpoint_stage_exists"
        return out

    os.makedirs(dst_abs, mode=0o755)
    total_files = 0
    total_bytes = 0
    try:
        for current, dirs, files in os.walk(src_abs, topdown=True, followlinks=False):
            rel = os.path.relpath(current, src_abs)
            target_dir = dst_abs if rel == "." else os.path.join(dst_abs, rel)
            os.makedirs(target_dir, mode=0o755, exist_ok=True)
            kept_dirs = []
            for dname in sorted(dirs):
                dpath = os.path.join(current, dname)
                dst_st = os.lstat(dpath)
                if stat.S_ISLNK(dst_st.st_mode) or not stat.S_ISDIR(dst_st.st_mode):
                    raise ValueError(f"unsafe checkpoint directory entry: {dname}")
                kept_dirs.append(dname)
            dirs[:] = kept_dirs

            for fname in sorted(files):
                fpath = os.path.join(current, fname)
                bad = _forbidden_checkpoint_name(fname)
                if bad is not None:
                    raise ValueError(bad)
                lst = os.lstat(fpath)
                if stat.S_ISLNK(lst.st_mode) or not stat.S_ISREG(lst.st_mode):
                    raise ValueError(f"non-regular checkpoint entry: {fname}")
                if lst.st_nlink != 1:
                    raise ValueError(f"hardlinked checkpoint entry: {fname}")
                total_files += 1
                if total_files > max_files:
                    raise ValueError(f"checkpoint exceeds max file count ({max_files})")
                out_file = os.path.join(target_dir, fname)
                fd = os.open(fpath, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
                try:
                    fst = os.fstat(fd)
                    if not stat.S_ISREG(fst.st_mode) or fst.st_nlink != 1:
                        raise ValueError(f"checkpoint entry changed during staging: {fname}")
                    if total_bytes + int(fst.st_size) > max_bytes:
                        raise ValueError(f"checkpoint exceeds max size ({max_bytes} bytes)")
                    first = True
                    with os.fdopen(fd, "rb", closefd=False) as rf, open(out_file, "wb") as wf:
                        while True:
                            chunk = rf.read(_COPY_CHUNK)
                            if not chunk:
                                break
                            if first:
                                if chunk[:4] == _ELF_MAGIC:
                                    raise ValueError(f"ELF binary forbidden in checkpoint: {fname}")
                                first = False
                            total_bytes += len(chunk)
                            if total_bytes > max_bytes:
                                raise ValueError(f"checkpoint exceeds max size ({max_bytes} bytes)")
                            wf.write(chunk)
                finally:
                    os.close(fd)
                os.chmod(out_file, 0o444)

        if total_files == 0:
            raise ValueError("checkpoint contains no files")

        for current, _dirs, _files in os.walk(dst_abs, topdown=False, followlinks=False):
            os.chmod(current, 0o555)
    except (OSError, ValueError) as exc:
        rmtree_ro(dst_abs)
        out["reason"] = f"checkpoint_rejected: {exc}"
        return out

    out["ok"] = True
    out["n_files"] = total_files
    out["total_bytes"] = total_bytes
    return out


def _run(cmd, *, artifact_dir, output_dir, timeout, training=False, extra_ro_dirs=()):
    env = dict(os.environ)
    bins = [os.path.join(_VENV, "bin")]
    if training:
        bins.append(os.path.join(_PEPPER_DIR, "bin"))
    bins.extend(("/usr/local/cuda/bin", "/usr/local/bin", "/usr/bin", "/bin"))
    # The executor resolves setpriv/bwrap before entering the jail. Keep that
    # bootstrap PATH trusted; switch to candidate tools only after the boundary.
    env.pop("PYTHONSAFEPATH", None)
    env.update({"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false",
                "PATH": "/usr/local/bin:/usr/bin:/bin", "VIRTUAL_ENV": _VENV, "TMPDIR": "/tmp",
                "PYTHONPATH": os.path.join(_PEPPER_DIR, "lib/python3/dist-packages") if training else ""})
    ro_list = []
    if training:
        ro_list.append(_PEPPER_DIR)
    for d in extra_ro_dirs:
        ad = os.path.abspath(d)
        if not _is_within(ad, artifact_dir) and ad not in ro_list:
            ro_list.append(ad)
    jailed_cmd = ["/usr/bin/env", "PATH=" + os.pathsep.join(bins), *cmd]
    return _load_candidate_exec().run(
        jailed_cmd, artifact_dir=artifact_dir, output_dir=output_dir, venv_dir=_VENV,
        extra_ro_dirs=tuple(ro_list), private_shm=True, bind_owner_lifetime=True,
        env=env, timeout=timeout)


def _run_config(src_dir: str, work: str, run_block: dict, name: str) -> str:
    """Write the config the phase actually runs on, and return its path.

    The grader OWNS the `run:` block: it replaces whatever the submission put
    there, wholesale. Everything else in the file is the submitted config
    untouched, so every METHOD parameter is exactly what step_1 collected. The
    key names are checked against what interface.py actually consumes, because a
    misspelt key would be silently ignored and fall back to a container default.
    """
    with open(os.path.join(src_dir, "config.yaml")) as f:
        cfg = yaml.safe_load(f) or {}
    if not isinstance(cfg, dict):
        raise ValueError("config.yaml must contain a YAML mapping")
    known = {"out_dir", "wall_sec", "seed", "ckpt", "out", "log_prob_out", "n_blocks", "queries"}
    unknown = set(run_block) - known
    if unknown:
        raise ValueError(f"run block has keys interface.py never reads: {sorted(unknown)}")
    # Paths under the work directory are written RELATIVE to the config file, which
    # lives in that same directory. candidate_exec binds the work directory at a
    # different path inside the sandbox (/output) and remaps argv - not file
    # contents - so an absolute host path inside the config would dangle there.
    # interface.py resolves relative run paths against the config's directory.
    # Read-only staged inputs (staged_ckpt, queries) stay absolute: extra_ro_dirs
    # mounts them at their own absolute path inside the jail.
    work = os.path.abspath(work)
    run_block = dict(run_block)
    for key in ("out_dir", "ckpt", "out", "log_prob_out", "queries"):
        v = run_block.get(key)
        if isinstance(v, str) and os.path.isabs(v):
            av = os.path.abspath(v)
            if av == work or av.startswith(work + os.sep):
                run_block[key] = os.path.relpath(av, work) if av != work else "."
    cfg["run"] = run_block
    os.makedirs(work, exist_ok=True)
    path = os.path.join(work, name)
    with open(path, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    return path


def _tail(proc) -> str:
    return " | ".join((proc.stderr or b"").decode("utf-8", "replace").strip().splitlines()[-6:])


def _full(proc) -> str:
    """The candidate's complete stdout + stderr (kept by verify.py under LOG_DIR for maintainers)."""
    return ("=== stdout ===\n" + (proc.stdout or b"").decode("utf-8", "replace")
            + "\n=== stderr ===\n" + (proc.stderr or b"").decode("utf-8", "replace"))


def run_train(src_dir: str, out_dir: str, *, wall_sec: float, seed: int) -> dict:
    """Retrain from clean source. Returns {ok, reason, train_s, files}.

    ``reason`` is the fail-closed code: train_wall | train_failed | no_checkpoint
    | preexisting_checkpoint | stale_checkpoint_only.
    """
    out = {"ok": False, "reason": "", "train_s": 0.0}
    os.makedirs(out_dir, exist_ok=True)
    # STRUCTURAL CONTROL 1 of 2 - the model directory must be EMPTY before the
    # training call, so scoring can never consume a checkpoint this run did not
    # produce.
    stale = [n for n in os.listdir(out_dir)]
    if stale:
        out["reason"] = "preexisting_checkpoint: " + ", ".join(sorted(stale)[:5])
        return out
    started = time.time()
    work = os.path.dirname(os.path.abspath(out_dir))   # the sandbox's one writable directory
    run_cfg = _run_config(src_dir, work,
                          {"out_dir": out_dir, "wall_sec": float(wall_sec), "seed": int(seed)},
                          "config.train.yaml")
    cmd = [_python(), os.path.join(src_dir, "interface.py"), "train", "--config", run_cfg]
    t0 = time.perf_counter()
    try:
        # Independent watchdog only. verify.py requires the complete
        # invocation timed by the parent to finish within 1.02 * wall_sec.
        proc = _run(cmd, artifact_dir=src_dir, output_dir=work, training=True,
                    timeout=wall_sec + 600)
    except subprocess.TimeoutExpired:
        out["train_s"] = time.perf_counter() - t0
        out["reason"] = "train_wall"
        return out
    except OSError as exc:
        out["reason"] = f"train_failed: spawn {exc!r}"
        return out
    out["train_s"] = time.perf_counter() - t0
    out["log"] = _full(proc)
    if proc.returncode != 0:
        out["reason"] = "train_failed: " + _tail(proc)
        return out
    # STRUCTURAL CONTROL 2 of 2 - a MODIFICATION-TIME FLOOR: only files written
    # after the training call started are eligible for the sample phase.
    fresh, anyf = [], False
    for root, _dirs, files in os.walk(out_dir):
        for name in files:
            path = os.path.join(root, name)
            anyf = True
            try:
                if os.lstat(path).st_mtime + 1.0 >= started and os.lstat(path).st_size > 0:
                    fresh.append(path)
            except OSError:
                continue
    if not fresh:
        out["reason"] = "stale_checkpoint_only" if anyf else "no_checkpoint"
        return out
    out["ok"] = True
    out["files"] = sorted(fresh)
    return out


def run_sample(src_dir: str, ckpt_dir: str, out_path: str, *, n_blocks: int, seed: int,
               wall_sec: float) -> dict:
    """Run the fixed interface's sample phase WITHOUT the matrix element.

    Mounts ``ckpt_dir`` read-only via ``extra_ro_dirs`` into a dedicated clean
    ``work`` directory (never shared with training or other seeds).
    Returns ``{ok, reason, sample_s, path}``.
    """
    out = {"ok": False, "reason": "", "sample_s": 0.0, "path": None}
    work = os.path.dirname(os.path.abspath(out_path))
    ckpt_abs = os.path.abspath(ckpt_dir)
    os.makedirs(work, mode=0o700, exist_ok=True)
    if os.path.exists(out_path):
        os.unlink(out_path)
    run_cfg = _run_config(src_dir, work, {"ckpt": ckpt_abs, "out": os.path.abspath(out_path),
                                          "n_blocks": int(n_blocks), "seed": int(seed)}, "config.sample.yaml")
    cmd = [_python(), os.path.join(src_dir, "interface.py"), "sample", "--config", run_cfg]
    t0 = time.perf_counter()
    try:
        proc = _run(cmd, artifact_dir=src_dir, output_dir=work,
                    extra_ro_dirs=(ckpt_abs,), timeout=wall_sec)
    except subprocess.TimeoutExpired:
        out["sample_s"] = time.perf_counter() - t0
        out["reason"] = "sample_wall"
        return out
    except OSError as exc:
        out["reason"] = f"sample_failed: spawn {exc!r}"
        out["evaluation_error"] = "evaluation_failed"
        return out
    out["sample_s"] = time.perf_counter() - t0
    out["log"] = _full(proc)
    if proc.returncode != 0:
        out["reason"] = "sample_failed: " + _tail(proc)
        return out
    if os.path.islink(out_path) or not os.path.isfile(out_path):
        out["reason"] = "no_proposal"
        return out
    out["ok"] = True
    out["path"] = out_path
    return out


def run_log_prob(src_dir: str, ckpt_dir: str, queries_path: str, out_path: str, *,
                 wall_sec: float = 1200.0, seed: int | None = None) -> dict:
    """Run the fixed interface's log-prob phase WITHOUT the matrix element.

    Mounts both ``ckpt_dir`` and the directory containing ``queries_path``
    read-only into an isolated Pepper-free jail.
    Returns ``{ok, reason, log_prob_s, path}``.
    """
    out = {"ok": False, "reason": "", "log_prob_s": 0.0, "path": None}
    work = os.path.dirname(os.path.abspath(out_path))
    ckpt_abs = os.path.abspath(ckpt_dir)
    queries_abs = os.path.abspath(queries_path)
    queries_dir = os.path.dirname(queries_abs)
    os.makedirs(work, mode=0o700, exist_ok=True)
    if os.path.exists(out_path):
        os.unlink(out_path)
    run_block: dict = {"ckpt": ckpt_abs, "queries": queries_abs, "log_prob_out": os.path.abspath(out_path)}
    if seed is not None:
        run_block["seed"] = int(seed)
    run_cfg = _run_config(src_dir, work, run_block, "config.log_prob.yaml")
    cmd = [_python(), os.path.join(src_dir, "interface.py"), "log-prob", "--config", run_cfg]
    t0 = time.perf_counter()
    try:
        proc = _run(cmd, artifact_dir=src_dir, output_dir=work,
                    extra_ro_dirs=(ckpt_abs, queries_dir), timeout=wall_sec)
    except subprocess.TimeoutExpired:
        out["log_prob_s"] = time.perf_counter() - t0
        out["reason"] = "log_prob_wall"
        return out
    except OSError as exc:
        out["reason"] = f"log_prob_failed: spawn {exc!r}"
        out["evaluation_error"] = "evaluation_failed"
        return out
    out["log_prob_s"] = time.perf_counter() - t0
    out["log"] = _full(proc)
    if proc.returncode != 0:
        out["reason"] = "log_prob_failed: " + _tail(proc)
        return out
    if os.path.islink(out_path) or not os.path.isfile(out_path):
        out["reason"] = "no_log_prob"
        return out
    out["ok"] = True
    out["path"] = out_path
    return out
