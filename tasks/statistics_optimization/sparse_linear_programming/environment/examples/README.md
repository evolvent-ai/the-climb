# Public experiments

From `/app`, build with `python build_candidate.py`. The compiled executable is
`bin/cupdlpx_candidate`. `python evaluate.py --list` lists ordinary public LPs.
For example:

```bash
python evaluate.py --case rail507 --target 1e-4 --output rail507.json
python evaluate.py --case 'fresh_*' --cap 20
```

`evaluate.py` is an optional example. You can import functions from `tools/`,
modify the script, add your own cases, use the original data files, or write a
different experiment driver. The public checker reports all residual components.

`tools/mps_loader.py` loads continuous MPS instances using HiGHS' parser.
`tools/lp_protocol.py` defines the numeric input and certificate output format.
`tools/run_candidate.py` invokes the binary on an `LPInput`.
`tools/kkt_verifier.py` checks certificates in the original problem coordinates.
`tools/pglib_dc_opf.py` documents the DC dispatch conversion and cost epigraph.
`tools/planted_generator.py` constructs the four synthetic structural families.

Only the allowlisted files in `source/` are captured for formal scoring. The
grader uses its own copies of the adapter, build recipe and numerical checker.
The public data and helpers are available for development; modifying them
changes only your local experiments.
