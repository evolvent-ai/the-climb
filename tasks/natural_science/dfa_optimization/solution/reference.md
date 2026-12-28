# dfa_optimization: reference methods

The recorded methods each have **one complete deterministic single-point sweep**.
The 146 reactions and 287 single points are chemical cases, not repeated runs.
Scientific sweep evidence is separate from current installation and bounded
runtime acceptance; installation checks do not add full scientific sweeps.

L1 is B97M-D4, L2 is MN15-L, and L3 is a three-block semilocal meta-GGA mixture with valence iso-orbital gating, 10-term spin correction, and D4 dispersion (0.740213, 287/287 converged single points). L4 is the measured wB97M-V hybrid
with VV10: an outside-class empirical horizon, not a mathematical ceiling.
The published-method comparison and archived single-point reference records
remain in the immutable evidence archive.

Per-subset metric anchors are named physical methods (r2SCAN-D4 and wB97M-V),
independent of ladder slot assignments. The fixed SCF protocol, derivative gate,
lockfile, hidden reaction pool and metric anchors define the scoring context.
Original source hashes and calibration context are preserved separately from
the current installation map; a renamed source tree is not a new calibration.

Resumable sweeps
require matching provenance manifests; source or scientific-context changes
reject old partial energies. Re-measurement and signing require a complete
qualified sweep, not an updated hash alone.

The canonical ladder files preserve exact values, source identities and signatures:

- [L1 metadata](../tests/ladder/l1/meta.yaml): B97M-D4 (meta-GGA + refitted DFT-D4 dispersion). [10.1002/jcc.26411](https://doi.org/10.1002/jcc.26411) [Upstream source](https://gitlab.com/libxc/libxc).
- [L2 metadata](../tests/ladder/l2/meta.yaml): MN15-L (published semilocal functional). [10.1021/acs.jctc.5b01082](https://doi.org/10.1021/acs.jctc.5b01082) [Upstream source](https://gitlab.com/libxc/libxc).
- [L3 metadata](../tests/ladder/l3/meta.yaml): three-block semilocal meta-GGA mixture with valence iso-orbital gating, spin correction, and D4 dispersion (`0.740213`).
- [L4 metadata](../tests/ladder/l4/meta.yaml): wB97M-V (range-separated hybrid + VV10 nonlocal correlation). [10.1063/1.4952647](https://doi.org/10.1063/1.4952647) [Upstream source](https://gitlab.com/libxc/libxc).

Historical paths in frozen scientific source comments identify their original
locations; the current tools use the same rung and scientific-context hashes.

Selected reference implementations remain under `solution/`; `solve.sh` installs
the declared reference into the task image. Retained upstream notices and bundled
licenses continue to apply. Build and replay use the fixed task environment.
