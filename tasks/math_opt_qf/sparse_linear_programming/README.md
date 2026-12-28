# sparse_linear_programming

**Sparse Linear Programming**

Improve a sparse continuous LP solver's certified time to `1e-6` accuracy on
one H100 SXM, 32 CPUs and 64 GiB host memory. The formal panel has four generated
structural instances and sixteen application LPs: static and ramped dispatch,
railway set-cover relaxations and patient-distribution transport. All problems
are feasible with finite optima. Each of the eight profiles receives 12.5% of
the score; original-coordinate float64 certificates gate shifted-log time credit
under a 60-second process cap per LP. Related topologies and time horizons make
this a bounded application benchmark.

[Instructions](instruction.md), the installed binary protocol, certificate
checker and fixed builder define the submission contract.
[task.toml](task.toml) pins the image and resources. `environment/` supplies the
public source workspace and development inputs; `tests/` supplies the protected
pipeline and frozen runnable references. Final reruns candidate and L1–L3 on
the same worker, interleaved by LP. [Reference methods](solution/reference.md)
describes the selected algorithms and their calibration.

Maintained by **The Climb**. L1 is Chen et al.'s
[HPR-LP](https://arxiv.org/abs/2408.12179v2), with its
[MIT license](solution/L1/hpr_lp/LICENSE). L2 is Lu et al.'s
[cuPDLPx](https://arxiv.org/abs/2507.14051v4); L3 combines interior-point and GPU primal-dual
methods with numerical refinement. Pinned cuPDLPx and PSLP sources are
Apache-2.0, and zlib uses its own license; the original
[cuPDLPx](environment/build/cupdlpx/LICENSE), [PSLP](environment/build/pslp/LICENSE)
and [zlib](environment/build/zlib/LICENSE) notices remain intact. Pinned submodules
and the build materializer reproduce the complete source trees, including when
Harbor leaves the checkouts empty. Exact revisions remain in
[UPSTREAM_MANIFEST.json](environment/UPSTREAM_MANIFEST.json).
Task-authored code uses the repository's [MIT license](../../../LICENSE).

Generated profiles come from the task's planted-certificate generator.
Application inputs use Power Grid Library v23.07 (CC BY 4.0), OR-Library railway
instances credited to Paolo Nobili, and the Carolan et al. PDS benchmark from
Hans Mittelmann's LP collection. That collection specifies no SPDX license;
no new license is asserted over those source data. [Public data credits](environment/data/public/README.md)
and the retained [PGLib license](environment/data/public/PGLib-LICENSE) give
attributions and conversion details; [application_sources.json](tests/application_sources.json)
binds formal source bytes. The reference document links the signed calibration.
