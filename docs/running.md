# Running The Climb

[Run one task](../README.md#run-one-task) · [Local Docker](#local-docker) · [Modal](#modal) · [The Climb Lite](#the-climb-lite) · [Results](#results) · [Building images](#building-images)

A trial can use up to 12 hours of agent time, followed by final verification. Add `--print-config` to a Harbor command to inspect the job without starting it.

## Prepare a run

Install [Git](https://git-scm.com/) and [uv](https://docs.astral.sh/uv/). If you already have a checkout, run `git submodule update --init --recursive` from its root and skip the clone.

```bash
git clone --recurse-submodules https://github.com/evolvent-ai/the-climb.git
cd the-climb
```

Install the project and activate its environment. For Modal, use `uv sync --extra modal` in the first line.

```bash
uv sync
source .venv/bin/activate
```

You can now run `climb validate tasks` to check all 31 tasks without a GPU or model credentials.

1. Copy [`.env.example`](../.env.example) to `.env` if needed. Set `OPENAI_API_KEY` and, for a custom endpoint, `OPENAI_API_BASE`.
2. In your shell, run `export MODEL="openai/<model-id>"` with `<model-id>` replaced by a model your endpoint serves.

Run the commands below from the repository root. Harbor pulls the image pinned in each task’s `task.toml`. All 31 images are public on GitHub Container Registry (GHCR), so Docker and Modal can pull them without GitHub credentials.

## Local Docker

Use a dedicated Linux host with Docker Compose. [Conditional Independence Testing](../tasks/statistics_optimization/conditional_independence_testing/instruction.md) requests four CPUs, 16 GiB of memory and 8 GiB of storage. To run another task, change the path after `-p` and check that your machine meets the hardware requirements in its `task.toml`.

```bash
harbor run -p tasks/statistics_optimization/conditional_independence_testing \
  --config infra/harbor.local.yaml \
  --env-file .env \
  --agent climb_bench.harness:JailedTerminus2 \
  --model "$MODEL"
```

The local profile loads the [Compose configuration](../infra/docker-compose.local.yaml) for the nested Bubblewrap sandbox. The agent and grader share the machine, so a mid-run `loop-test` call uses the resources already allocated to the trial.

To download the image separately, use the full `docker_image` value from [`task.toml`](../tasks/statistics_optimization/conditional_independence_testing/task.toml), including its SHA-256 digest.

```bash
task=tasks/statistics_optimization/conditional_independence_testing
image=$(awk -F'"' '/^docker_image = / {print $2; exit}' "$task/task.toml")
docker pull "$image"
```

## Modal

Install the Modal dependencies with `uv sync --extra modal` and authenticate your Modal workspace with `modal setup`. The [single-task](../infra/harbor.modal.yaml) and [Lite](../infra/harbor.cpu-and-single-gpu.yaml) profiles use public images by default.

```bash
harbor run -p tasks/statistics_optimization/conditional_independence_testing \
  --config infra/harbor.modal.yaml \
  --env-file .env \
  --agent climb_bench.harness:JailedTerminus2 \
  --model "$MODEL"
```

## The Climb Lite

The [Lite profile](../infra/harbor.cpu-and-single-gpu.yaml) runs 11 CPU tasks and 11 single-GPU tasks on Modal. It allows **22 concurrent trials** with one attempt each. Complete the [Modal setup](#modal) and check your resource limits before launching the batch.

```bash
harbor run --config infra/harbor.cpu-and-single-gpu.yaml \
  --env-file .env \
  --agent climb_bench.harness:JailedTerminus2 \
  --model "$MODEL" \
  --print-config
```

Remove `--print-config` to launch the batch.

## Results

Harbor writes a trial’s scalar reward to `verifier/reward.json`. Open `verifier/reward_detail.json` for its final measurements, L1–L3 decisions and Horizon Index. Each level requires an improvement strictly greater than the [task’s margin](../src/climb_bench/clear_policy.json). The Horizon Index is zero unless the agent clears L3.

Replace `my-job` with the job directory printed by Harbor. The summary counts each trial once and reports unavailable decisions separately for each level.

```bash
climb aggregate jobs/my-job --json
```

## Building images

Official evaluations use the digest in `[environment].docker_image` in each `task.toml`. Reusing that image requires no build. Some tasks also require maintainer-provided inputs to build from source, including private evaluation panels or reference data.

When developing a task for which you have the build inputs, run `climb build-image` from the repository root. It stages the shared runtime and grading files that the Dockerfile expects. To test a local tag, set `docker_image` in a separate checkout of the task and run it with the local Docker profile.

```bash
task=tasks/statistics_optimization/conditional_independence_testing
climb build-image "$task" --tag "task-${task##*/}:dev"
```

Modal needs an image in a registry it can read. If you publish a development build, use a registry namespace you control. A successful `climb build-image --push` updates the source task’s digest, so review the resulting diff before committing. For grader changes, see [the authoring guide](../infra/coresident/AUTHORING.md).

For a private development image, set `environment.kwargs.registry_secret` in a copy of the Modal profile to the name of a Modal secret containing `REGISTRY_USERNAME` and `REGISTRY_PASSWORD`. The [E-Gateway profile](../infra/harbor.egateway-modal.yaml) supports ephemeral GHCR credentials.
