# generalizable_iqa

**Generalizable IQA**

Train a blind image-quality predictor on KonIQ-10k that generalizes across datasets.
Evaluation rebuilds training from captured source and fixed public inputs, then measures
cross-dataset rank correlation.

Task ID: `tasks/generalizable_iqa`.

[Instructions](instruction.md) · [Task configuration](task.toml) ·
[Reference methods](solution/reference.md)

## Credits and sources

Task author: **The Climb**.

- **OpenAI CLIP** is an [MIT-licensed pinned dependency](https://github.com/openai/CLIP/tree/d05afc436d78f1c48dc0dbf8e5980a9d471f35f6).
- **LIQE** training and fidelity loss in `solution/common/` are adapted from
  [the official source](https://github.com/zwx8981/LIQE/tree/a64655f7b84b9543b513394472851884cde5b257),
  with its [MIT notice](solution/third_party/LIQE-LICENSE) retained.
- **SIND** in `solution/L1/` follows the [published implementation](https://github.com/ZachL1/SIND/tree/712d0e9f8be615cf15936ff2a5f63691dec19b13),
  whose README declares MIT.
- **CLIP-IQA+** is a maintenance comparator
  following [the official source](https://github.com/IceClear/CLIP-IQA/tree/061fd3c7b1b40839959777897c764792760d693c),
  with its [S-Lab noncommercial license](solution/third_party/CLIP-IQA-LICENSE) retained.

## Data

The 7,046 KonIQ training and 1,000 validation images are fetched from the private
Hugging Face mirrors in [environment/hf-data.json](environment/hf-data.json) and
installed at `/app/data`. The seven-family hidden pool is rebuilt from pinned
source archives and installed at `/opt/task_grader/assets/hidden`;
[tests/pool_manifest.json](tests/pool_manifest.json) binds its prepared files.

| Dataset | Publication credit |
|---|---|
| KonIQ-10k | Hosu et al., TIP 2020, DOI [10.1109/TIP.2020.2967829](https://doi.org/10.1109/TIP.2020.2967829) |
| KADID-10k | Lin et al., QoMEX 2019 |
| CSIQ | Larson and Chandler, J. Electronic Imaging 2010 |
| LIVE-in-the-Wild | Ghadiyaram and Bovik, TIP 2016 |
| AGIQA-3K | Li et al., 2023 |
| PIPAL | Gu et al., ECCV 2020 |
| SPAQ | Fang et al., CVPR 2020 |
