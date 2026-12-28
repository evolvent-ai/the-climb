# Running The Climb

[Quickstart](../README.md#quickstart) · [Local Docker](#local-docker) · [Modal](#modal) · [The Climb Lite](#the-climb-lite) · [Results](#results) · [Building images](#building-images)

The quickstart checks the repository and prints a job configuration. The commands below start real trials. A trial can use up to 12 hours of agent time, followed by final verification. Model and cloud compute charges depend on your providers.

## Prepare a run

Start in the repository root with the virtual environment from the [quickstart](../README.md#quickstart) active. These examples use Harbor 0.25.0 and Modal 1.6.3.

1. Install the runner with `uv pip install 'harbor[modal]==0.25.0' 'modal==1.6.3'`.
2. Copy [`.env.example`](../.env.example) to `.env` if you do not have one. Set `OPENAI_API_KEY` and, for a custom endpoint, `OPENAI_API_BASE`. Keep this file in the repository root and out of Git.
3. Set `MODEL` in your shell to a model your endpoint serves, using Harbor’s `openai/<model-id>` format. The `openai/example-model` value in the quickstart is only for inspecting the configuration.
4. Check that your GitHub account can read the task’s private package in [GitHub Container Registry](https://docs.github.com/en/packages/working-with-a-github-packages-registry/working-with-the-container-registry). For a classic personal access token, use the `read:packages` scope.

The 31 private task images live under `ghcr.io/evolvent-ai/the-climb/`. Each task pins an image by digest in `task.toml`. Harbor pulls that exact version when a trial starts.

The example below uses [Conditional Independence Testing](../tasks/statistics_optimization/conditional_independence_testing/instruction.md). Its [task configuration](../tasks/statistics_optimization/conditional_independence_testing/task.toml) requests 4 CPUs, 16 GiB of memory and 8 GiB of storage. To try another task, change `task` before exporting.

```bash
repo="$PWD"
task=tasks/statistics_optimization/conditional_independence_testing
release="$repo/../climb-release"
climb export-task "$task" "$release" --clear-version strict-clear-v1
```

Each export needs a new destination. It includes the task, the shared runtime and the Harbor profiles. The versioned verifier reports L1–L3 passes alongside the task’s original measurements. The source files and image pins in this checkout stay unchanged.

## Local Docker

Use a Linux host with Docker and Compose. For a GPU task, match the GPU count and type in its `task.toml`. Log in to GHCR with your GitHub username and enter your package token at the password prompt.

```bash
docker login ghcr.io
(
  cd "$release" || exit 1
  harbor run --config infra/harbor.local.yaml \
    --env-file "$repo/.env" \
    -p "$task" --agent climb_bench.harness:JailedTerminus2 \
    -m "${MODEL:?Set MODEL to your provider/model-id}"
)
```

The local profile loads the [Compose configuration](../infra/docker-compose.local.yaml) for the nested Bubblewrap sandbox. Run it on a dedicated evaluation host. The agent and the evaluator share the machine, so a mid-run `loop-test` call uses the resources already allocated to this trial.

## Modal

Use an authenticated Modal workspace. Create a Modal secret named `task-ghcr` with the fields `REGISTRY_USERNAME` and `REGISTRY_PASSWORD` for your GitHub username and package token. The [Modal profile](../infra/harbor.modal.yaml) reads this secret when it pulls the pinned image. If your Modal endpoint supports ephemeral registry credentials, see the [E-Gateway profile](../infra/harbor.egateway-modal.yaml).

```bash
(
  cd "$release" || exit 1
  harbor run --config infra/harbor.modal.yaml \
    --env-file "$repo/.env" \
    -p "$task" --agent climb_bench.harness:JailedTerminus2 \
    -m "${MODEL:?Set MODEL to your provider/model-id}"
)
```

To inspect a job before spending compute, add `--print-config` to the Harbor command. Use `--dry-run` to run Harbor’s preflight checks on a host configured for your backend.

## The Climb Lite

The [Lite profile](../infra/harbor.cpu-and-single-gpu.yaml) lists 11 CPU tasks and 11 single-GPU tasks. It allows **22 concurrent trials** with one attempt each. Check your resource limits before launching the batch.

From the repository root, export the full catalog so the profile can resolve every task path. The profile selects only the 22 Lite tasks.

```bash
catalog="$repo/../climb-catalog"
climb export-task tasks "$catalog" --clear-version strict-clear-v1
(
  cd "$catalog" || exit 1
  harbor run --print-config --config infra/harbor.cpu-and-single-gpu.yaml \
    --env-file "$repo/.env" \
    --agent climb_bench.harness:JailedTerminus2 \
    -m "${MODEL:?Set MODEL to your provider/model-id}"
)
```

Remove `--print-config` to launch the batch. To run a single multi-GPU task from Full, use its path in the single-task example and request the hardware specified by that task.

## Results

Harbor writes results under `jobs/<job-name>/` in the exported directory. The agent can use intermediate scores to select a method. The leaderboard uses the final verifier’s measurements.

For a cohort of runs with a prepared input manifest, the following commands export and aggregate the versioned results. The manifest binds each run to its original measurements, reference values, scientific checks and source hashes. The [export implementation](../src/climb_bench/clear_results.py) defines the required fields.

```bash
climb export-clear-results clear-inputs.json clear-results.json \
  --clear-version strict-clear-v1
climb aggregate clear-results.json --clear-version strict-clear-v1 --json
```

See the [scoring rules](../README.md#scoring) and [task-specific margins](../src/climb_bench/clear_policy.json) for the interpretation of each level.

## Building images

Official evaluations use the digest in `[environment].docker_image` in each `task.toml`. Reusing that image requires no build. Some tasks also require maintainer-provided inputs to build from source, including private evaluation panels or reference data.

When developing a task for which you have the build inputs, run `climb build-image` from the repository root. It stages the shared runtime and grading files that the Dockerfile expects. To test a local tag, change `docker_image` in a fresh **exported copy** of the task and run it with the local Docker profile.

```bash
climb build-image "$task" --tag "task-${task##*/}:dev"
```

Modal needs an image in a registry it can read. If you publish a development build, use a registry namespace you control. A successful `climb build-image --push` updates the source task’s digest, so review the resulting diff before committing. For grader changes, see [the authoring guide](../infra/coresident/AUTHORING.md).
