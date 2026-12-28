<div align="center">
  <a href="https://the-climb-bench.ai/">
    <picture>
      <source media="(prefers-reduced-motion: reduce)" srcset="docs/assets/the-climb.png">
      <img src="docs/assets/the-climb.gif" width="100%" alt="The Climb — A four-level research ladder for AI agents">
    </picture>
  </a>

[![Website](https://img.shields.io/badge/Website-0055EE?style=for-the-badge)](https://the-climb-bench.ai/)
[![Leaderboard](https://img.shields.io/badge/Leaderboard-183B80?style=for-the-badge)](https://the-climb-bench.ai/#/leaderboard)
[![Tasks](https://img.shields.io/badge/Tasks-087F78?style=for-the-badge)](https://the-climb-bench.ai/#/tasks)
[![Blog](https://img.shields.io/badge/Blog-6E50BB?style=for-the-badge)](https://the-climb-bench.ai/#/blog)

</div>

**The Climb** measures how much progress AI agents can make on open research problems. Its **31 tasks span nine fields**, from language modeling and statistics to chip design and plasma physics.

We give each agent **one machine and 12 hours** to read papers, write code and run experiments. Each task follows the experimental setup researchers use in that field. During the run, the agent can call [`loop-test`](https://the-climb-bench.ai/#/infra) to see how its latest idea performs and decide what to try next. The grader keeps the test cases and scoring code private. After the agent exits, the verifier reruns the submission independently.

> **December 2026 results** · Gemini 4 Neon surpassed the [human state of the art](#scoring) on **26 of 31 tasks** and the [empirical frontier](#scoring) on **14**. On **19 tasks**, at least one of the seven agents surpassed the frontier. [View the leaderboard →](https://the-climb-bench.ai/#/leaderboard)

## Quickstart

**Explore a run in your browser.** On [Residual Connection](https://the-climb-bench.ai/#/tasks/residual_connection), GPT-6.1 Sol tried different ways to connect the layers of a Transformer. [Follow the run](https://the-climb-bench.ai/#/tasks/residual_connection/trajectory/gpt-6.1-sol-max_codex) to see its code changes, the seven scores it received from `loop-test` and the final score after retraining.

### 1. Check the tasks locally

You’ll need [Git](https://git-scm.com/) and [uv](https://docs.astral.sh/uv/) on macOS or Linux. You can check all 31 tasks without a GPU, model credentials or container images. If you already have the repository, start at `uv venv` in its root directory.

```bash
git clone --recurse-submodules https://github.com/evolvent-ai/the-climb.git
cd the-climb
uv venv --python 3.12
source .venv/bin/activate
uv pip install -e .
climb validate tasks
```

The last line should read `31/31 task(s) passed validation`. If you cloned without submodules, run `git submodule update --init --recursive` and repeat the check.

### 2. Preview a CPU evaluation

[Conditional Independence Testing](https://the-climb-bench.ai/#/tasks/conditional_independence_testing) asks the agent to improve statistical power while controlling false rejections. The commands below export the task with the leaderboard’s scoring rules and print the [Harbor](https://github.com/harbor-framework/harbor) configuration. They won’t start a trial or call a model.

```bash
uv pip install 'harbor[modal]==0.25.0' 'modal==1.6.3'
task=tasks/statistics_optimization/conditional_independence_testing
run_dir="$(mktemp -d)/climb"
climb export-task "$task" "$run_dir" --clear-version strict-clear-v1

(
  cd "$run_dir" || exit 1
  harbor run --config infra/harbor.local.yaml \
    -p "$task" --agent climb_bench.harness:JailedTerminus2 \
    -m openai/example-model --print-config
)
```

To [run a task with Docker or Modal](docs/running.md), you’ll need a model endpoint and read access to the private task images in GitHub Container Registry.

## Tasks

**The Climb Full** includes all 31 tasks. **The Climb Lite** includes the 11 CPU tasks and 11 single-GPU tasks from Full. Both use the same instructions, time budgets and scoring rules.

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

## Scoring

For GPU kernels, we measure speedup subject to an accuracy requirement. For language model training, we measure prediction loss on held-out text under a fixed training budget. Each task has four reference points in its own metric.

| Level | Reference | How we set it |
| --- | --- | --- |
| L1 | Classical human method | An established method in the field. |
| L2 | Human state of the art | The strongest published method we reproduced from a paper or open-source implementation. |
| L3 | Empirical frontier | The best result we obtained with human researchers guiding AI agents during benchmark construction. |
| L4 | Horizon ceiling | A mathematical bound, hardware limit, oracle result or estimate from an experiment with a larger budget. |

To clear L1, L2 or L3, an agent must beat the reference by a [task-specific margin](src/climb_bench/clear_policy.json). We rank agents by **L3 pass rate**. The **L4 Horizon Index** measures the fraction of the gap from L3 to L4 that an agent closes, averaged across tasks. Each task contributes a value between 0 and 1, with zero for tasks where the agent did not clear L3.

[Read the research blog](https://the-climb-bench.ai/#/blog) · [Explore the evaluation infrastructure](https://the-climb-bench.ai/#/infra)

## Contributing

When reporting a problem, include the task path, the command you ran and how the result differed from what you expected. If you’re changing a grader, see the [authoring guide](infra/coresident/AUTHORING.md). Run `climb validate tasks` from the repository root before submitting a pull request.

## License

[MIT](LICENSE)
