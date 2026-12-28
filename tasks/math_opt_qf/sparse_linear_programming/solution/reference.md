# Reference methods and calibration

The verifier measures the candidate and all three reference solvers on
one H100 SXM. It interleaves them by case. All 20 cases use one accuracy
target of 1e-6 and a 60-second process cap. An independent KKT check
in the original coordinates determines whether a solution earns credit.

| Role | Implementation | Provenance |
| --- | --- | --- |
| Origin | Zero credit for no timely valid certificate | Metric definition |
| L1 | HPR-LP v0.1.0 | Chen et al., arXiv:2408.12179v2, PolyU-IOR/HPR-LP commit 1941fbcfbf2dae14e4a439b22f0ea1e1c05f4a29 |
| L2 | cuPDLPx v0.3.0 | Lu et al., arXiv:2507.14051v4, MIT-Lu-Lab/cuPDLPx commit 3a6e31059c1554dd74e6e61277c6008610bacf41 |
| L3 | GPU primal-dual hybrid gradients and interior-point solves with Newton or active-set refinement | Source tree pinned by the signed calibration |
| L4 | Unit upper bound with γ = 1 | Every per-target credit is at most one |

The human rungs retain the published algorithms, including their preprocessing,
restarts and adaptive controls. HPR's Julia/CUDA compatibility changes are
recorded in L1/COMPATIBILITY_PATCH.md. L2's source matches the pinned release.
The C adapter and HPR adapter request stopping margins for the independent
original-coordinate checker. Solver-reported convergence is not accepted as a
certificate. Failures of that external criterion remain visible in the reports.

The baseline is the mathematical zero for no timely certified target.
Within each track the verifier averages cases by profile and then takes
the mean of the profile scores. The four generated cases and 16 application
cases contribute equal total track weight.

Three workers measured the official panel. Four independent panels tested
the same ordering. In the official runs the mean scores were
L1 0.379909, L2 0.491969, L3 0.892403.
These means describe the calibration. The final verifier computes live
reference values and leaves the reference scores unset in metadata.

The [private calibration receipt](https://huggingface.co/datasets/Jakumetsu/the-climb-bench-eval/resolve/3b1608aa481afabac83f1455630ee16b6c0183c5/archives/objects/24ae661e34452a3c5a3163ca823ea47838b8f86560c0b23fbe72415fa5656b07) binds the measurement
reports, source archives, binaries, application data and runtime. The
historical runtime manifest is retained to validate the original installed
software. The [application source list](../tests/application_sources.json)
records the inputs used by the certificate checker.
