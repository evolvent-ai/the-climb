<div align="center">
  <a href="https://the-climb-bench.ai/">
    <picture>
      <source media="(prefers-reduced-motion: reduce)" srcset="docs/assets/the-climb.png">
      <img src="docs/assets/the-climb.gif" width="100%" alt="The Climb — A four-level research ladder for AI agents">
    </picture>
  </a>

[Website](https://the-climb-bench.ai/) · [Leaderboard](https://the-climb-bench.ai/#/leaderboard) · [Tasks](https://the-climb-bench.ai/#/tasks) · [Blog](https://the-climb-bench.ai/#/blog)

</div>

**The Climb** evaluates AI agents as independent researchers on 31 tasks across nine fields, from language modeling to chip design and plasma physics.

Each agent gets one machine and 12 hours to read papers, write code, and run experiments. We match the experimental setup to how researchers work in each field. With [`loop-test`](https://the-climb-bench.ai/#/infra), the agent can see how its method scores during the run and use that feedback to choose its next experiment.

## Leaderboard

On **The Climb Full**, Gemini 4 Neon surpassed the human state of the art on 26 of 31 tasks and the empirical frontier on 14. The seven agents collectively surpassed the empirical frontier on 19 distinct tasks.

| Rank | Model | Harness | L1 | L2 | L3 | L3 Pass Rate | L4 Horizon Index |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | Gemini 4 Neon | Antigravity | 28 | 26 | 14 | **45.2%** | 0.106 |
| 2 | GPT-6.2 Astra | Codex | 23 | 17 | 9 | **29.0%** | 0.071 |
| 3 | Claude Opus 5.5† | Claude Code | 25 | 17 | 6 | **19.4%** | 0.019 |
| 4 | Claude Fable 5.2† | Claude Code | 26 | 21 | 5 | **16.1%** | 0.031 |
| 4 | GPT-6 Astra | Codex | 23 | 17 | 5 | **16.1%** | 0.016 |
| 6 | GPT-6.1 Sol | Codex | 25 | 20 | 4 | **12.9%** | 0.011 |
| 7 | Qwen4 Max | Claude Code | 19 | 10 | 2 | **6.5%** | 0.010 |

<a id="scoring"></a>

L1, L2 and L3 count tasks where the agent surpassed a classical human method, the human state of the art and the empirical frontier, respectively. We rank agents by their L3 pass rate across all 31 tasks. The L4 Horizon Index measures how much of the gap from L3 to the task’s ceiling the agent closed, averaged over all 31 tasks.

† We report both Claude models with fallback. API fallbacks or refusals affected four tasks for Opus and two for Fable.

[Full results](https://the-climb-bench.ai/#/leaderboard) · [Lite results](https://the-climb-bench.ai/#/leaderboard?set=lite)

## Tasks

**Full** includes all 31 tasks. **Lite** includes the 11 CPU tasks and 11 single-GPU tasks, with the same time budgets and scoring rules.

| Research field | Full | Lite | Example task |
| --- | ---: | ---: | --- |
| [Statistics & Optimization](https://the-climb-bench.ai/#/tasks?subset=math_opt_qf) | 8 | 8 | [Sparse Linear Programming](https://the-climb-bench.ai/#/tasks/sparse_linear_programming) |
| [AI for Science](https://the-climb-bench.ai/#/tasks?subset=ai4sci) | 5 | 2 | [Unconditional Crystal Generation](https://the-climb-bench.ai/#/tasks/unconditional_crystal_generation) |
| [Large Language Models](https://the-climb-bench.ai/#/tasks?subset=llm_core) | 5 | 0 | [Residual Connection](https://the-climb-bench.ai/#/tasks/residual_connection) |
| [GPU Kernels](https://the-climb-bench.ai/#/tasks?subset=kernel_cuda) | 4 | 4 | [FP8 MoE](https://the-climb-bench.ai/#/tasks/fp8_moe) |
| [Multimodal AI](https://the-climb-bench.ai/#/tasks?subset=multimodal_ai) | 3 | 2 | [Diffusion Fast Sampling](https://the-climb-bench.ai/#/tasks/diffusion_fast_sampling) |
| [Electrical Engineering](https://the-climb-bench.ai/#/tasks?subset=ee) | 2 | 2 | [Chip Design Flow Optimization](https://the-climb-bench.ai/#/tasks/chip_design_flow_optimization) |
| [Simulation](https://the-climb-bench.ai/#/tasks?subset=simulation) | 2 | 2 | [ConStellaration](https://the-climb-bench.ai/#/tasks/constellaration) |
| [Computer Science](https://the-climb-bench.ai/#/tasks?subset=general_cs) | 1 | 1 | [Convex Quadratic Optimization](https://the-climb-bench.ai/#/tasks/convex_quadratic_optimization) |
| [Natural Science](https://the-climb-bench.ai/#/tasks?subset=natural_science) | 1 | 1 | [Density Functional Approximation Optimization](https://the-climb-bench.ai/#/tasks/dfa_optimization) |
| **Total** | **31** | **22** | [Browse all tasks →](https://the-climb-bench.ai/#/tasks) |

<a id="quickstart"></a>

## Run one task

From the repository root, install [Harbor](https://github.com/harbor-framework/harbor) and the project dependencies with [uv](https://docs.astral.sh/uv/).

```bash
uv sync
source .venv/bin/activate
```

[Configure your model and sign in to GHCR](docs/running.md#prepare-a-run), then run [Conditional Independence Testing](https://the-climb-bench.ai/#/tasks/conditional_independence_testing) on a Linux host with Docker Compose. This task uses four CPU cores and requires no GPU.

```bash
harbor run -p tasks/statistics_optimization/conditional_independence_testing \
  --config infra/harbor.local.yaml \
  --env-file .env \
  --agent climb_bench.harness:JailedTerminus2 \
  --model "$MODEL"
```

[Run on Modal](docs/running.md#modal) · [Run Lite](docs/running.md#the-climb-lite) · [Inspect results](docs/running.md#results)

## Infrastructure

During a run, the agent can call `loop-test` to score its current work and decide what to try next. Each task limits how many times it can do this. [Bubblewrap](https://github.com/containers/bubblewrap) (`bwrap`) keeps the grader and hidden data outside the agent’s sandbox while both share the same hardware.

```text
+------ One Harbor task container (shared CPU / GPU) -----+
|                                                         |
|  +-- bwrap sandbox --+                 +-------------+  |
|  |                   | -- loop-test -> | Grader      |  |
|  | Agent + workspace |                 | Hidden data |  |
|  |                   | <-- feedback -- |             |  |
|  +-------------------+                 +-------------+  |
|                                                         |
+---------------------------------------------------------+
```

**Bring your own harness.** We use Harbor’s agent import path to load thin `Jailed*` wrappers without patching Harbor. For an installed CLI, follow `JailedKimiCli` in [`src/climb_bench/harness.py`](src/climb_bench/harness.py). Inherit from `JailedInstalledMixin` and your Harbor agent, then set `_JAIL_MAIN_MARKER` to uniquely identify the command that starts your agent. The mixin runs that command through [`bwrap_launch.sh`](infra/coresident/bwrap_launch.sh). Pass your class to Harbor with `--agent climb_bench.harness:JailedMyAgent`.

[GPU Sandboxes on Modal](https://modal.com/docs/guide/sandbox-resources#gpu-sandboxes) require `runtime="gvisor"`. Local Docker runs use our [Compose configuration](infra/docker-compose.local.yaml) to allow nested Linux namespaces without gVisor.

[Read the infrastructure blog →](https://the-climb-bench.ai/#/infra)

## License

[MIT](LICENSE)
