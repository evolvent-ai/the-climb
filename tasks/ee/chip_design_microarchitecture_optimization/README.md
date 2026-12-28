# chip_design_microarchitecture_optimization

**Chip Design Microarchitecture Optimization**

Optimize FlooNoC router RTL under a fixed physical-design flow and full-system
communication tests. The objective combines normalized area, delay, and link-resource
use.

Task ID: `the-climb-bench/chip-design-microarchitecture-optimization`.

[Instructions](instruction.md) · [Task configuration](task.toml) ·
[Reference methods](solution/reference.md)

[Historical validation status](https://huggingface.co/datasets/Jakumetsu/the-climb-bench-eval/blob/a8541927a6f7301c3923e77e0caef3a975f0f428/archives/objects/129008667a6f0502eca54b32ce600286429384c3e51afe45f2d48b114ace0bf7)

## Run with Harbor

Follow the [shared setup](../../../docs/running.md#prepare-a-run) and
[Modal instructions](../../../docs/running.md#modal), then run from the
repository root. The [task configuration](task.toml) pins the private GHCR
image and requests a Modal VM with 48 CPUs and 256 GiB of memory.

```bash
harbor run -p tasks/ee/chip_design_microarchitecture_optimization \
  --config infra/harbor.modal.yaml \
  --env-file .env \
  --agent climb_bench.harness:JailedTerminus2 \
  --model "$MODEL"
```

On E-Gateway, use `infra/harbor.egateway-modal.yaml` and the shared registry
credentials. The research phase allows 10 `loop-test` calls within 12 hours.
The harness confirms agent exit and drains feedback before the two-hour final
verification window.

The image build uses the same [qualified RISC-V workload binaries](environment/_delivery/qualified-software.json)
recorded in the [historical installed-image lock](environment/task_runtime/installed-lock.json).

## Sources and licenses

PULP Platform's [FlooNoC](https://github.com/pulp-platform/FlooNoC/tree/959fb172670a7910fcee94c2d82e460c07c0a24c)
provides the router RTL, and [Gwaihir](https://github.com/pulp-platform/gwaihir/tree/fb9ade4e1844a883985753640ed0c00bc52702c1)
provides the original system and communication workloads.
[OpenROAD-flow-scripts](https://github.com/The-OpenROAD-Project/OpenROAD-flow-scripts/tree/3451ca1f56902a49baf50bb8eba345eb709cf9c8)
provides the fixed ASAP7 implementation flow. Exact revisions and model hashes
are recorded in [source_lock.json](environment/source_lock.json).

FlooNoC hardware uses the [Solderpad Hardware License 0.51](environment/vendor/FlooNoC-LICENSE-SHL);
its software uses [Apache License 2.0](environment/vendor/FlooNoC-LICENSE-APACHE).
The original source headers and both license texts are retained.

The bundled [S25FS512S Verilog model](environment/vendor/s25fs512s.v) is Free Model
Foundry's unchanged version 1.11 (2020-06-17), copyright 2012–2020 Free Model Foundry.
It supplies serial-flash simulation for the original Cheshire/Gwaihir testbench.
The [upstream model](https://freemodelfoundry.com/fmf_vlog_models/flash/s25fs512s.v)
is distributed with its original header and [GNU GPL version 2](environment/vendor/COPYING.GPL-2).

Initialization downloads the separate Microchip/Young 24FC1025 EEPROM model;
its redistribution review remains open in
[the task issues](https://huggingface.co/datasets/Jakumetsu/the-climb-bench-eval/blob/a8541927a6f7301c3923e77e0caef3a975f0f428/archives/objects/14ae2ef94bc5ccbf89684b12ae1c3a7423ad8e9d3fc9ac97f07f55464e5cb180).
