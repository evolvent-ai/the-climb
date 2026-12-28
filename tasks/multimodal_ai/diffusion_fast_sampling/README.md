# diffusion_fast_sampling

**Diffusion Fast Sampling**

Design a training-free few-step sampler for a frozen flow-matching image-generation
teacher. Improve generated-image quality under a fixed budget of counted network
evaluations.

Task package: `tasks/diffusion_fast_sampling`.

[Instructions](instruction.md) · [Task configuration](task.toml) ·
[Reference methods](solution/reference.md)

## Sources and licenses

The public teacher and FID helpers are small retained upstream source snapshots.
Their original headers and bundled notices remain with the code.

| Material | Source and retained license record |
|---|---|
| `environment/teacher/_sit_lib/` | [SiT](https://github.com/willisma/SiT), commit `cbde832a40b153ccc79603412409da9c9b0c568c`. MIT; the full notice is in `_sit_lib/LICENSE.txt`, with provenance headers on the source files. |
| `environment/fid/_lib/` | NVIDIA EDM/StyleGAN3 detector-loading helpers. The seven source headers state CC BY-NC-SA 4.0 and link to the [license](https://creativecommons.org/licenses/by-nc-sa/4.0/). The exact upstream revision and a standalone license file were not retained. |
| SiT-XL/2 checkpoint | [ModelScope mirror](https://modelscope.cn/models/AI-ModelScope/SiT-XL-2-256/resolve/master/SiT-XL-2-256.pt) of the SiT release. Its SHA256 is pinned in `task.toml` and checked during the build; the releasing SiT repository declares MIT. |
| SD-VAE decoder | [stabilityai/sd-vae-ft-mse](https://huggingface.co/stabilityai/sd-vae-ft-mse). The build and loader use the immutable revision in `task.toml`; the fetched model card declares MIT. |
| Inception FID detector | [NVIDIA NGC StyleGAN3 research release](https://api.ngc.nvidia.com/v2/models/nvidia/research/stylegan3/versions/1/files/metrics/inception-2015-12-05.pkl). Its SHA256 is pinned in `task.toml` and checked during the build. The original artifact license text is not bundled here. |

The build fetches the frozen models and detector, then copies trusted assets into
the private grader directory. `environment/hf-data.json` separately pins the
participant calibration statistics and grader-only FID reference and memorization
bank by immutable dataset revision, size and SHA256. The build validates those
files with an ephemeral `hf_token` secret.
