<div align="center">
  <a href="https://the-climb-bench.ai/">
    <picture>
      <source media="(prefers-reduced-motion: reduce)" srcset="docs/assets/the-climb.png">
      <img src="docs/assets/the-climb.gif" width="100%" alt="The Climb: Benchmarking AI Agents on Research Hill Climbing">
    </picture>
  </a>

<h1 align="center">The Climb: Benchmarking AI&nbsp;Agents<br> on Research Hill&nbsp;Climbing</h1>

<p>
  <a href="https://the-climb-bench.ai/"><img src="docs/assets/badges/website.svg" alt="Website" height="28"></a>
  <a href="https://the-climb-bench.ai/#/leaderboard"><img src="docs/assets/badges/leaderboard.svg" alt="Leaderboard" height="28"></a>
  <a href="https://the-climb-bench.ai/#/tasks"><img src="docs/assets/badges/tasks.svg" alt="Tasks" height="28"></a>
  <a href="https://the-climb-bench.ai/#/blog"><img src="docs/assets/badges/blog.svg" alt="Blog" height="28"></a>
  <a href="https://hub.harborframework.com/orgs/zjwu0522/collections/3fa88a85-9d85-40bb-85e4-84634b30be3c/trials"><img src="docs/assets/badges/harbor-hub.svg" alt="Harbor Hub" height="28"></a>
  <a href="https://huggingface.co/datasets/Jakumetsu/the-climb-official-release"><img src="docs/assets/badges/trajectories.svg" alt="Hugging Face Trajectories" height="28"></a>
</p>

</div>

**The Climb** evaluates AI agents as independent researchers on **31 tasks across nine fields**, from language modeling to chip design and plasma physics.

Each agent gets **one machine and 12 hours** to read papers, write code, and run experiments. We match the experimental setup to each field. During a run, the agent can call [`loop-test`](https://the-climb-bench.ai/#/infra) to measure its progress and choose the next experiment.

> **[Follow a research run →](https://the-climb-bench.ai/#/tasks/residual_connection/trajectory/gpt-6.1-sol-max_codex)** Watch GPT-6.1 Sol test new ways to connect Transformer layers, with seven rounds of feedback on *Residual Connection*.

## Leaderboard

**The Climb Full** · Ranked by L3 pass rate &nbsp; [Full results ↗](https://the-climb-bench.ai/#/leaderboard) &nbsp; [Lite results ↗](https://the-climb-bench.ai/#/leaderboard?set=lite)

| # | Model | L3 Pass&nbsp;Rate | L1 | L2 | L3 | L4 Index | Harness |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | Gemini 4 Neon | **45.2%** | 28 | 26 | 14 | 0.106 | Antigravity |
| 2 | GPT-6.2 Astra | **29.0%** | 23 | 17 | 9 | 0.071 | Codex |
| 3 | Claude Opus 5.5† | **19.4%** | 25 | 17 | 6 | 0.019 | Claude Code |
| 4 | Claude Fable 5.2† | **16.1%** | 26 | 21 | 5 | 0.031 | Claude Code |
| 4 | GPT-6 Astra | **16.1%** | 23 | 17 | 5 | 0.016 | Codex |
| 6 | GPT-6.1 Sol | **12.9%** | 25 | 20 | 4 | 0.011 | Codex |
| 7 | Qwen4 Max | **6.5%** | 19 | 10 | 2 | 0.010 | Claude Code |

Gemini 4 Neon surpassed the human state of the art on **26 of 31** tasks and the empirical frontier on **14**. Together, the seven agents surpassed the frontier on **19 distinct tasks**.

<sub>† API fallbacks or refusals affected four tasks for Opus and two for Fable. Both results include fallback.</sub>

<a id="scoring"></a>

<details>
<summary><strong>How to read the four levels</strong></summary>

| Level | Reference | What the column shows |
| --- | --- | --- |
| **L1** | Classical human method | Tasks where the agent beat the baseline |
| **L2** | Human state of the art | Tasks where the agent beat the best published method we reproduced |
| **L3** | Empirical frontier | Tasks where the agent beat the best result we achieved with human-guided agents |
| **L4** | Horizon ceiling | The average fraction of the gap from L3 to the ceiling that the agent closed |

Agents must beat each L1–L3 reference by the [task’s margin](src/climb_bench/clear_policy.json). The **L3 pass rate** divides the L3 count by 31. The **L4 Horizon Index** averages over all 31 tasks, with zero for each task that did not clear L3.

</details>

### Inside a run · Muon Orthogonalization

GPT-6.2 Astra called `loop-test` seven times on one B200. Its kernel reached a peak speedup of **8.86×** over the reference implementation. The independent final evaluation measured **8.26×**.

[![GPT-6.2 Astra’s seven loop-test measurements over 489 steps, followed by the independent final measurement.](docs/assets/muon-loop-test.png)](https://the-climb-bench.ai/#/tasks/muon_orthogonalization/trajectory/gpt-6.2-astra-max_codex)

<sub>From the <a href="https://the-climb-bench.ai/#/blog">Research Blog, Figure 6</a>. Circles show feedback during the run. The square shows the final score.</sub>

## Tasks

**Full** covers all 31 tasks. **Lite** covers 22 of them (11 CPU and 11 single-GPU), with the same time budgets and scoring rules.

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

Run [Conditional Independence Testing](https://the-climb-bench.ai/#/tasks/conditional_independence_testing) on <a href="https://modal.com/"><img src="docs/assets/modal-mark.svg" width="23" alt=""> <strong>Modal</strong></a>. This task uses four CPU cores and requires no GPU.

**1. Install [Harbor](https://github.com/harbor-framework/harbor) and the Modal SDK** from the repository root with [uv](https://docs.astral.sh/uv/).

```bash
uv sync --extra modal
source .venv/bin/activate
```

**2. Configure access.** [Set up `.env` and export `MODEL`](docs/running.md#prepare-a-run), then [sign in to Modal](docs/running.md#modal). All 31 task images are public and require no GitHub credentials.

**3. Launch the trial.** Add `--print-config` to preview the job without starting it.

```bash
harbor run -p tasks/statistics_optimization/conditional_independence_testing \
  --config infra/harbor.modal.yaml \
  --env-file .env \
  --agent climb_bench.harness:JailedTerminus2 \
  --model "$MODEL"
```

[Run locally with Docker](docs/running.md#local-docker) &nbsp; · &nbsp; [Run Lite](docs/running.md#the-climb-lite) &nbsp; · &nbsp; [Inspect results](docs/running.md#results)

## Infrastructure

**How does `loop-test` work?** The agent and grader share one machine, so the grader can evaluate a checkpoint in place. [Bubblewrap](https://github.com/containers/bubblewrap) (`bwrap`) keeps the grader and hidden data outside the agent’s sandbox. Each task limits how many times the agent can ask for feedback.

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

**No Harbor patches.** We load thin `Jailed*` wrappers through Harbor’s `--agent module:Class` interface. The wrapper launches the agent’s main process through [`bwrap_launch.sh`](infra/coresident/bwrap_launch.sh).

<details>
<summary><strong>Bring your own harness · Pi example</strong></summary>

For a CLI based on Harbor’s `BaseInstalledAgent`, add a class below `JailedInstalledMixin` in [`src/climb_bench/harness.py`](src/climb_bench/harness.py). For example, Harbor 0.25.0 starts Pi with `pi --print --mode json`:

```python
from harbor.agents.installed.pi import Pi


class JailedPi(JailedInstalledMixin, Pi):
    _JAIL_MAIN_MARKER = "pi --print --mode json "
    _JAIL_BIND_RW = JailedInstalledMixin._JAIL_BIND_RW + ("/tmp/harbor-pi-agent",)
    _JAIL_BIND_RO = ("/tmp/harbor-pi-mcp-adapter",)
```

After adding the class, pass `--agent climb_bench.harness:JailedPi` to Harbor. For other CLIs, choose a marker that matches only the main command and bind the configuration paths it needs inside the sandbox.

</details>

<details>
<summary><strong>GPU sandboxes and local Docker</strong></summary>

[GPU Sandboxes on Modal](https://modal.com/docs/guide/sandbox-resources#gpu-sandboxes) require `runtime="gvisor"`. Local Docker runs use our [Compose configuration](infra/docker-compose.local.yaml) to allow nested Linux namespaces without gVisor.

</details>

[Read the infrastructure blog →](https://the-climb-bench.ai/#/infra)

## Resources

| Resource | What you’ll find |
| --- | --- |
| [Research Blog](https://the-climb-bench.ai/#/blog) | How we chose the tasks, set the four levels, and compared agents across fields. |
| [Evaluation Infrastructure](https://the-climb-bench.ai/#/infra) | How the agent gets feedback while the grader and test data stay outside its sandbox. |
| [Agent Trajectories](https://the-climb-bench.ai/#/tasks/muon_orthogonalization/trajectory/gpt-6.2-astra-max_codex) | Follow GPT-6.2 Astra’s code changes between the seven measurements above. |
| [Shared Hardware Case Study](https://the-climb-bench.ai/#/cases/shared-hardware) | Why the grader reuses the agent’s machine and how waiting for another machine can change a run. |

This repository is licensed under the [MIT License](LICENSE).
