# Untuned default point

Version flow-default-point-v2 uses the published default for each parameter. The method buys one fresh full post-route evaluation and waits for its own job. It stops on rejection, an incomplete result or a mismatched point. The grader applies its usual physical checks and measures hypervolume from the current run.

The separate measured default normalizes costs for every search. It never supplies a free observation or a predetermined score. The reference receives the same time and resource limits as the search methods and chooses to stop after its only job.

To reproduce from the task checkout, use the trusted calibration helper with `materialize --method default_point` on a clean installed APP. Run the original final verifier with seed 0. The helper maps `source/task_tuner.py` to `autotuner/flow_tuner.py` and `source/config.yaml` to the APP configuration. The package initializer and the two public prior assets are unchanged. Only the standard grader evaluates the resulting point.

The editable NSGA-II search retains its `starter` installer and its historical first run. The [ladder specification](../../tests/ladder/spec.json) records the version change and identifies the original evidence.
