# Private loop-test submission observations: schema v1

Enable the outer oracle's observer with:

```text
TASK_EVALUATION_EVIDENCE_DIR=/var/lib/task/evaluations
TASK_PRIVATE_AUDIT_RECEIPT=/opt/task_grader/private/last_evaluation.json
```

Statistics tasks already set the second variable to
`/opt/task_grader/private/evaluation_audit.json`. Keep that existing value.
The observer loads from `TASK_INFRA_DIR` (default `/opt/task_infra`). The task's
normal co-resident directory copy supplies the helper.

The default behavior remains unchanged when the evidence directory is unset.
Observer failures log only a fixed description and exception type. They do
not change loop-test feedback, test accounting, evaluator execution or scoring.

## Files and visibility

Each budgeted submission gets a new directory:

```text
/var/lib/task/evaluations/submit-0001/start.json
/var/lib/task/evaluations/submit-0001/result.json
```

Directories are owned by the outer oracle, mode `0700`; JSON files are mode
`0600` and created exclusively. Production runs the oracle as root. Numbering
resumes after the greatest existing submission directory. An interrupted
observation may have only `start.json`; a missing result is unknown evidence.

The configured directory must be absolute, have no symlink components, and
overlap none of the agent's system, workspace, socket, log or optional mounts.
The configured production path is absent from the agent mount namespace;
`candidate_exec.py` also rejects binds overlapping `/var/lib/task`. This path is
exported by Harbor after the trial as `artifacts/loop-test-evaluations/`.

## Common fields

Both JSON files use `schema_version: "task-evaluation-submit-v1"`.

| Field | Type | Meaning |
| --- | --- | --- |
| `submit_id` | string | Directory name, such as `submit-0001`. |
| `status` | string | `started` in start.json; `finished` in result.json. These describe the observer. |
| `started_utc` | UTC ISO string | Beginning of the outer oracle invocation, before process launch. |
| `owner_uid` | integer | UID of the outer observer; production expects `0`. |
| `oracle_timeout_sec` | number | Actual configured oracle deadline. |
| `tests_left_after_submit` | integer | Remaining budget after this attempt was charged. |
| `spec_sha256` | SHA256 or null | Hash of `TASK_TESTS_DIR/ladder/spec.json` observed before invocation. |
| `spec_observation` | string | File observation status. |
| `budget` | object | Available finite `time_limit_sec`, `time_limit_sec_per_instance`, `expected_cases`, and explicitly declared `expected_public_cases`. |
| `snapshot` | object | Archive observation described below. |
| `evaluation_scope` | string | `audit_changed_during_serial_oracle_window`. |

`snapshot` contains `status`, `filename`, `sha256`,
`scope: "declared_paths_before_oracle"`, and
`evaluated_source_bound: false`. The snapshot is the existing archive of
declared source paths captured before the oracle runs. The evaluator can read
live `/app` bytes, so the archive hash is not an evaluated candidate hash.
Archive name and hash are null when no snapshot was available.

## Result fields

| Field | Type | Meaning |
| --- | --- | --- |
| `ended_utc` | UTC ISO string | End of the outer invocation. |
| `wall_sec` | positive number | Elapsed time measured with the monotonic clock, including launch and process cleanup. |
| `process_exit_code` | integer or null | Real subprocess exit code; negative for a signal; null when unavailable. |
| `timed_out` | boolean | The daemon's oracle timeout fired. |
| `cancelled` | boolean | Process died by signal and the oracle timeout did not fire; includes cancel/drain termination. |
| `result` | object | Existing feedback outcome: boolean `ok` and an optional fixed error code; `status: unavailable` if the call did not return feedback. Scores and arbitrary text are omitted. |
| `spec_unchanged` | boolean | The spec was observed before and after with the same SHA256. |
| `evaluation` | object | Freshness and projected audit observation, below. |

The fixed error codes retained in `result` are `oracle_timeout`, `cancelled`,
`oracle_no_output`, `oracle_failed`, the three shared backend codes
`evaluation_failed`, `evaluation_timeout`, and `invalid_submission`, and the
published LA/Spec hard-limit codes listed in the
[runtime contract](README.md#per-task-oracle-contract). Arbitrary error text is
omitted. The backend's exit code and the feedback outcome remain separate
observations. A finite zero score is a valid feedback result; neither a score
value nor exit zero establishes that an audit asserted a complete evaluation.
Historical wrappers may have returned zero scores after evaluator exceptions;
their original observations retain that behavior and are not reclassified.

## Audit freshness and summary

`evaluation` contains `status`, `audit_sha256`, `summary`, and
`freshness_check: "before_after_identity_time_and_sha256"`.

The observer reads at most 16 MiB from a regular, stable audit file. It checks
device, inode, size, nanosecond modification/change times and SHA256 before
and after invocation, and requires a changed file with a filesystem write time
inside the invocation window. Identity is checked again while reading.

| Status | Interpretation |
| --- | --- |
| `fresh` | A changed, stable JSON object was observed in the invocation window. |
| `stale` | The previous audit file's identity and bytes are unchanged. |
| `missing` / `unconfigured` | No audit file or audit path was available. |
| `unavailable` / `changed_while_reading` | File could not be safely observed. |
| `freshness_unproven` | The before observation did not establish an existing or absent audit. |
| `outside_run_window` | The changed file's timestamps do not lie within the invocation window. |
| `invalid_json` | A fresh file was observed, but it was not a JSON object. Its hash is retained. |

Only `fresh` has a summary. Every other status has `summary: null`; only
`fresh` and `invalid_json` retain an `audit_sha256`. A fresh partial audit from
a failing, cancelled or timed-out process remains a partial observation.

The summary uses an explicit field whitelist:

- Nonnegative integer counts: `cases`, `case_count`, `failed_cases`,
  `public_diagnostic_cases`, `regular_cases`, `stability_cases`,
  `primary_error_checks`.
- Finite numbers: `metric`, `agent_metric`, `complete_evaluation_wall_sec`,
  `time_limit_sec`, `time_limit_sec_per_instance`, `candidate_compute_sec`,
  `evaluation_wall_sec`, `trusted_generator_sec`, `peak_memory_mb`.
- `complete`: copied only when the audit itself supplies a boolean. Its absence
  means the audit made no completion assertion.
- Exact lowercase SHA256 values from the top level or the audit's `manifest`:
  `audit_fingerprint_sha256`, `panel_fingerprint_sha256`, `panel_fingerprint`,
  `suite_fingerprint_sha256`, `input_fingerprint_sha256`,
  `public_input_fingerprint_sha256`, `generator_revision_sha256`,
  `family_definition_sha256`, `reference_calibration_sha256`.
- Derived counts only: `manifest_case_count` is the length of
  `manifest.instances`; `run_count` is the length of `runs`. When all run rows
  have the existing mathematical status and call/checkpoint fields,
  `failed_run_count` counts non-OK or zero-work rows. This tally makes no
  scoring or full-evaluation assertion.

The observer exports no raw audit, arbitrary strings, seeds, roots, per-case
rows, trajectories, provider bodies or candidate outputs. It adds no fields
to the agent's loop-test reply. Reports should retain unknown/partial states and
compare counts, declared budgets and process outcome as separate observations.
