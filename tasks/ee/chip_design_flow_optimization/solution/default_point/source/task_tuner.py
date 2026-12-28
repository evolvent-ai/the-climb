"""Measure the task's published default configuration once, without tuning."""


def tune(config: dict, evaluator) -> None:
    """Buy one full post-route evaluation and wait for that exact job."""
    if config != {}:
        raise ValueError("The default-point reference has no tuning settings")
    defaults = {name: spec["default"] for name, spec in evaluator.domain["parameters"].items()}
    if not defaults:
        raise ValueError("Empty parameter domain")
    jobs = evaluator.evaluate([defaults], fidelity="post_route")
    if len(jobs) != 1:
        raise RuntimeError("The single default point was not admitted")
    records = evaluator.wait(jobs)
    if (len(records) != 1 or records[0]["job_id"] != jobs[0]
            or records[0]["fidelity"] != "post_route"
            or records[0]["canonical_config"] != defaults
            or records[0]["status"] != "ok"):
        raise RuntimeError("The default point did not complete a valid post-route evaluation")
