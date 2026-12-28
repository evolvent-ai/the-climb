"""The Climb benchmark tooling.

Two responsibilities, deliberately small:
  - validate:  check a task directory against the task spec.
  - aggregate: roll per-task reward.json files into benchmark-level LADDER metrics.

Everything else (building images, running agents, the reference-ordering release
gate) is done through Harbor + Docker; this package is the pure-Python glue.
"""

__version__ = "0.1.0"
