# Chip Design Microarchitecture Optimization: historical native qualification

These files preserve the private native-model qualification at source
`31694222ccfcc3ee1dcbd3daf9150c844bc73e38`. Its lock includes that snapshot's
README and deployment code; use the exact snapshot to reproduce the commands
below. For current runs, see the task's
[shared Harbor entrypoint](../../../tasks/ee/chip_design_microarchitecture_optimization/README.md#run-with-harbor).

This task-specific host launcher admits one private qualification trial on the
image and profile pinned in `approved_lock.json`. It preserves the shared jail,
original agent loop, evaluator and scoring code. Public redistribution remains a
separate decision; see the task's [sources and licenses](../../../tasks/ee/chip_design_microarchitecture_optimization/README.md#sources-and-licenses).

From the repository root, check the source and deployment identity:

```bash
uv run python infra/deployments/chip_design_microarchitecture_optimization/identity.py \
  tasks/ee/chip_design_microarchitecture_optimization
```

Validate an owner-private Harbor job configuration:

```bash
uv run python infra/deployments/chip_design_microarchitecture_optimization/launch.py \
  --task tasks/ee/chip_design_microarchitecture_optimization --config /private/job.json
```

The default validates offline. Add `--execute` to allocate and run the trial.
Ordinary Harbor agent selection does not enable this mandatory deployment and
budget profile. Use Harbor 0.15.0 and Modal 1.6.1.

The current lock selects the native profile: `gpt-6.1-sol`, `max` effort and Codex
0.163.0 with its builtin OpenAI provider and the user's ChatGPT OAuth login.
Set `agents[0].env.CODEX_AUTH_JSON_PATH` to an owner-private auth cache file.
The adapter creates a fresh remote Codex home, removes the remote credential copy
after the agent phase and rejects API-key or custom-base-URL overrides. Terminus
and Oracle profiles require their own matching approved lock; Terminus also
requires the pinned tmux 3.2a-4ubuntu0.2 binary.

## Files and qualification

| File | Role |
|---|---|
| README.md | Operator commands and deployment contract |
| approved_lock.json | Approved private image, profile, resources, file maps and evidence |
| policy.py | Separately reviewed lock and computation pins |
| identity.py | Offline source, resource and approval checks |
| launch.py | Mandatory production entry; offline unless `--execute` |
| launcher.py | Harbor configuration and combined trial deadline |
| production_modal.py | Owned private VM creation, qualification and lifecycle |
| [Task tests/qualify.py](../../../tasks/ee/chip_design_microarchitecture_optimization/tests/qualify.py) | Guest root checks of installed source, tools, calibration and resources |
| profiles.py | Native and Terminus budget enforcement |
| native_adapter.py | Pinned native Codex transport and credential lifecycle |
| oracle_profile.py | Supervised Harbor Oracle lifecycle |
| guard.py | Single-trial host deadline |
| cleanup.py | Bounded final admission and owned-resource cleanup |

The current lock binds task source, required deployment modules and observed
installed files separately. `policy.py` pins the lock without recursive hashing.
Signed evaluator, calibration and ladder assets retain their original identities;
these gates never create measurements or approvals. Historical evidence is
available through the lock's [immutable archive locator](https://huggingface.co/datasets/Jakumetsu/the-climb-bench-eval/resolve/a8541927a6f7301c3923e77e0caef3a975f0f428/archives/objects/2e82e1adc2bde4f61c44482949486d0bc70d26ae6ad25f5deb61cd4d58ec4102).

Cold startup runs `/opt/task_noc/delivery/initialize.py` before the shared
healthcheck, with a 300-second healthcheck cap. Keep `environment/Dockerfile` so
Harbor does not upload a fallback workspace before initialization. The private
budget helper comes from `environment/_delivery/research_budget.py`; the host
`tests/test.sh` is the locked final entry. The launcher stages the task's
`tests/qualify.py` at `/opt/task_grader/noc/tests/qualify.py` and the host lock at
`/opt/task_grader/noc/production_deployment/lock.json` before qualification.
Image builds include the same qualification source through the existing
`_task/grader` context. `identity.py` and the task's `tests/qualify.py` define
the exact source-to-installed maps and readiness checks.

## Resources and lifecycle

The private VM uses 48 CPU, 262144 MiB and a 57600-second TTL, with no resource or
image overrides, persistent Volume, mounted secrets or compose configuration.
The agent phase is 43200 seconds including feedback; final verification has a
separate 7200-second cap. Ten feedback calls share the agent window, and final
verification remains mandatory. Before research starts, readiness requires at
least 50400 + 120 seconds of VM lifetime remaining.

The host and guest enforce the combined 50400-second ceiling. Final admission
requires a root terminal receipt and successful shared `loop-test` drain; a
native timeout or nonzero exit alone is insufficient. Terminus additionally
requires confirmation of its original tmux session termination. Missing readiness,
unknown cancellation or failed drain stops the owned VM.

The owner-private trial receipt records session, image, tags and creation state
before allocation. Reconcile an unknown create through the same app and tags;
do not retry while ownership is unresolved. Cleanup is confirmed only when
`terminate(wait=True)` returns an integer exit code, within its 120-second cap.
