# chip_design_flow_optimization

**Chip Design Flow Optimization**

Design a budgeted search over RTL-to-GDS flow parameters for a fixed Ibex design and
SKY130HD implementation flow, optimizing multiple chip-implementation objectives.

Task ID: `tasks/chip_design_flow_optimization`.

[Instructions](instruction.md) · [Task configuration](task.toml) ·
[Reference methods](solution/reference.md)

## Sources and credit

The engineering workspace is The OpenROAD Project's
[OpenROAD-flow-scripts](https://github.com/The-OpenROAD-Project/OpenROAD-flow-scripts/tree/ce8d36a7fef0ab9c47d183bcf078bce0f60f5a54),
including its flow scripts, AutoTuner, designs and platforms. The task uses the
following upstream work:

| Component | Upstream credit and license source | Task use |
| --- | --- | --- |
| ORFS and AutoTuner | [The OpenROAD Project, BSD-3-Clause build/run scripts](https://github.com/The-OpenROAD-Project/OpenROAD-flow-scripts/blob/ce8d36a7fef0ab9c47d183bcf078bce0f60f5a54/LICENSE_BUILD_RUN_SCRIPTS) | RTL-to-GDS workspace and tuner integration. |
| OpenROAD and OpenSTA | [OpenROAD, BSD-3-Clause](https://github.com/The-OpenROAD-Project/OpenROAD/blob/4ee14b488230e046c2e52d9094df85ccf299ac80/LICENSE); [OpenSTA, GPL-3.0-or-later](https://github.com/The-OpenROAD-Project/OpenSTA/blob/b5f3a02b33b8ae1739ace8a329fde94434711dd6/README.md#license) | Physical implementation and timing analysis. |
| Yosys and ABC | [Yosys, ISC](https://github.com/The-OpenROAD-Project/yosys/blob/3e0dc2ff1ee0dfec10e96b7eaaa774231ba4a248/COPYING); [UC Berkeley ABC notices](https://github.com/YosysHQ/abc/blob/2188bc71228b0788569d83ad2b7e7b91ca5dcc09/copyright.txt) | Logic synthesis and mapping. |
| KLayout | [KLayout source](https://www.klayout.org/downloads/source/klayout-0.28.8.tar.gz) and the installed package's GPL notices | GDS generation and the task's physical-rule checks. |
| Ibex | [lowRISC, Apache-2.0](https://github.com/lowRISC/ibex/blob/77d801001554cce8fe69e742e96539eecbe74425/LICENSE) | Fixed processor RTL, supplied as ORFS's converted Verilog snapshot. |
| SKY130 HD | [Google/SkyWater, Apache-2.0](https://github.com/google/skywater-pdk-libs-sky130_fd_sc_hd/blob/ac7fb61f06e6470b94e8afdf7c25268f62fbd7b1/LICENSE); [ORFS DRC deck, GPL-3.0](https://github.com/The-OpenROAD-Project/OpenROAD-flow-scripts/blob/ce8d36a7fef0ab9c47d183bcf078bce0f60f5a54/flow/platforms/sky130hd/drc/sky130hd.lydrc) | Public cells, timing libraries, layout and extraction assets. |
| Optuna | [Optuna contributors, MIT](https://github.com/optuna/optuna/blob/v4.5.0/LICENSE) | The editable NSGA-II starting method. |

The [RATuner reference](solution/L1/README.md) independently implements
Peng Xu and colleagues' [RATuner: Retrieval-Augmented VLSI Flow Design Parameter
Tuning Framework](https://www.cse.cuhk.edu.hk/~byu/papers/C329-DATE2026-RATuner.pdf),
DATE 2026.

[toolchain_manifest.json](environment/toolchain_manifest.json) records the fixed
source commits, tool versions, binary identities and task adapters. The adapters
wire CTS clustering parameters, omit optional GUI image export and derive the
15 ns task constraint from the original Ibex SDC.

The image build uses [fetch_sources.py](environment/build/fetch_sources.py) to
retrieve pinned source archives and
[package_redistribution.py](environment/build/package_redistribution.py) to retain
component notices, installed Eigen headers and package-source mappings. Source
archives and their inventory live at `/opt/flow/sources/`; retained notices
and source mappings live at `/opt/flow/redistribution/`. The pinned task image
also retains additional dependency sources and recipes under
`/usr/share/doc/task-openroad/`; installed package notices remain under
`/usr/share/doc/`. These inventories include
Astral's uv, CUDD, LEMON, spdlog, Google OR-Tools, Boost and Eigen alongside the
tools above. Component-specific terms remain with their sources. The optional
`flow/designs/src/fifo` example is excluded because its own notice supplies no
redistribution grant.

## Parameter-documentation embeddings

[semantic_prior.json](environment/assets/semantic_prior.json) provides nine
1024-dimensional unit vectors, ordered by `parameter_names`, as a shared public
prior for tuning. It embeds names and descriptions from the public
[parameter specification](environment/parameter_domain.json). The model is BAAI's MIT-licensed
[BGE-large-en-v1.5](https://huggingface.co/BAAI/bge-large-en-v1.5/tree/d4aa6901d3a41ba39fb536a557fa166f842b0e09),
revision `d4aa6901d3a41ba39fb536a557fa166f842b0e09`. Credit: Shitao Xiao, Zheng
Liu, Peitian Zhang and Niklas Muennighoff,
[C-Pack: Packaged Resources To Advance General Chinese Embedding](https://arxiv.org/abs/2309.07597).

The offline preparation follows the documentation-embedding method of Yuan Pu
and colleagues' [Customized Retrieval Augmented Generation and Benchmarking for
EDA Tool Documentation QA](https://arxiv.org/abs/2407.15353v2).
[build_prior.py](https://huggingface.co/datasets/Jakumetsu/the-climb-bench-eval/blob/a8541927a6f7301c3923e77e0caef3a975f0f428/archives/objects/a12bc24606b200b44eaa95b672e282c475a53f22bce97ddeaea05feab4e943da) constructs 270 triplets
from fixed query templates, matching parameter descriptions and term-substitution
hard negatives, then performs two contrastive-training epochs with batch size
16, sequence length 128 and temperature 0.05. Its
[preparation commands](https://huggingface.co/datasets/Jakumetsu/the-climb-bench-eval/blob/a8541927a6f7301c3923e77e0caef3a975f0f428/archives/objects/f4ed8f9a86d9c2de0c6c28329dcedbae16dd525f7867973dcddfef62d42cfd11) describe
the dependencies and pinned-model input. The table's metadata records the
training settings and corpus, model and vector identities.
[semantic_prior_applicability.json](environment/assets/semantic_prior_applicability.json)
binds it to the ordered parameter specifications. Parameter changes require an
applicability review; unrelated clock or tool metadata changes do not change
the embedding inputs.
