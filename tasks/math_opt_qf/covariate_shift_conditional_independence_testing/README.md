# covariate_shift_conditional_independence_testing

**Covariate-Shift Conditional Independence Testing**

Extend model-X conditional-independence testing to bounded covariate shift in continuous
variables, using the declared approximate route and evaluating both false-rejection
control and power.

[Instructions](instruction.md) · [Task configuration](task.toml) ·
[Reference methods](solution/reference.md)

This is the scientific Level 2 extension of the FrontierStats conditional-
independence problem. The source-rerun contract evaluates candidate-supplied
primitive p-values; the grader validates repeated-sampling validity and power
without recalibrating a submitted ranking. The scientific motivation includes
[Covariate Shift Corrected Conditional Randomization Test](https://arxiv.org/abs/2405.19231).
The precise implemented scope is the task's bounded-tilt continuous-variable
model, rather than a distribution-free validity claim.

`environment/` supplies the editable starter and fixed public API under `/app`.
Feedback and final verification restore the fixed files, execute the submitted
source with its live virtual environment in an offline read-only sandbox, and
fork a fresh candidate process for each case. Four independent jails process
sequential case shards. The generator meter counts scalar draws from the
supplied service; a method's own sampler is constrained by wall time, not charged
as use of that service.

The final panel's root is private and fixed. Its disclosed generator family is
public, while roots, parameters, pairing, and truth remain grader-only. The
evaluation claim concerns repeated simulation over that family. The current
release is signed and pinned in `task.toml`; [reference.md](solution/reference.md)
identifies the release evidence and reference provenance.

Maintainer entrypoints retain their actual consumers:

- `solution/solve.sh` installs a selected reference candidate; `solution/L1`–`L3`
  hold its source and provenance, mirrored under `tests/_solution`.
- `solution/run_calibration.py` is also staged by the image builder as
  `/opt/task_grader/calibrate_ladder.py`. `solution/sign_release.py` and
  `solution/provision_audit_roots.py` are read by the shared publication and
  calibration tools. `solution/build_validity_contract.py` is the declared
  validity-contract generator. These files stay at their existing paths.
- The task's own `tests/` directory retains the runtime grader and its signed
  inputs. Secret provisioning is described in [tests/private/README.md](tests/private/README.md).

Historical records are available at the immutable
[e582bfedc task revision](git:e582bfedc259a80b1e5535d1bafe123c399a43a3:tasks/math_opt_qf/covariate_shift_conditional_independence_testing).
The image pin identifies the published payload, including its historical files;
changes to the repository tree take effect only in a separately qualified image.
