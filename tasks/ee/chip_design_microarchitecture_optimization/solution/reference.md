# FlooNoC reference methods

All references use the locked 128-bit Gwaihir/ASAP7 evaluator, a hold-repair
margin of 115 ps, six broadcast sizes and all five physical clocks. The
Multiplane baseline has valid points at 10000, 7500 and 5000 ps and uses
the 5000 ps point for normalization. The 32768-byte broadcast completed in
10638 cycles. The baseline score is 1.0.

| Level | Method | Score |
|---|---|---|
| L1 | CreditBased-3, VcCredit with shared wide channels and FIFO depths 3/2 | 1.111854806118173 |
| L2 | Preemptive VC, VcPreemptValid with shared wide channels and FIFO depths 2/2 | 1.4543165824275246 |
| L3 | Ordered multicast acquisition with boundary-aware reduction and dual-slot input/output buffers | 6.22620922134779 |
| L4 | Linear stretch endpoint with gamma = 1 | 12 |

L1 and L2 retain their original author configurations and source signatures.
L3 combines the per-port datapath from Opus 5.5 with the ordered acquisition
strategy from GPT-6.2 Astra. Constant functions are declared at module scope.
The installer verifies all eleven editable files and reconstructs the full
74-file RTL capture against the fixed baseline. Its manifest only describes
installation. Scientific evidence is separate.

The measured L3 passed all six system tests. The geometric mean of its cycle
ratios was 1.0037996560965194. Area, cycle-weighted register delay and active
link bits produced valid points at 10000, 7500 and 5000 ps. The flows at 3500
and 2500 ps both exited with status 2 and supplied no costs. Neither timed out.
Their underlying cause is unresolved. The score uses the three valid points
and retains both failed attempts. These tests do not establish deadlock freedom
under arbitrary traffic.

## Verification

Run solution/solve.sh in a fresh prepared image. It calls install_reference.py
to check the baseline and source manifest. The original tests/test.sh performs
the final evaluation under the research-budget controller. Compare result.json
and run/receipt.json with the [content binding](../tests/ladder/l3/binding_20261218.json)
and recompute the feedback with tests/pipeline/step_2_runner.py.

The L3 source digest hashes the sorted compact JSON map from each captured
RTL path to its raw SHA-256 digest. Its signature is the SHA-256 of the
canonical binding file, serialized with sorted keys, compact separators,
ASCII escaping and no trailing newline. This binds the evaluator, calibration,
full RTL, raw measurement and selected score. The binding records a reference
measurement. Installed-image qualification is a separate gate. The 12-point
endpoint is empirical. The mathematical sanity ceiling is 27.
