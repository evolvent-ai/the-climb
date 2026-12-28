"""Grader scoring pipeline for diffusion-fast-sampling (the canonical three stages).

    step_1_submission -- build the source-only scoring copy + restore [files].fixed
    step_2_runner     -- execute a generator in an isolated, parent-counted worker (no metric)
    step_3_scorer     -- compute the trusted FID metric + memorization guard from the produced
                         latents (never runs agent code; imports no other step)

Shared modules living beside the steps (the constellaration shape -- no separate lib/):

    fid_inception     -- official inception-2015-12-05 detector + FID_infinity (byte-identical
                         to the agent-visible environment/fid copy; used by step_3_scorer)
    score_core        -- fixed input draw + VAE-decode -> features -> FID_infinity + memguard
                         (step_3_scorer, and verify.py for the fixed input draw)
    ladder_math       -- L1/L2/L3 + horizon math; verify.py only (loop-test carries no ladder)

The ENTRYPOINTS drive these three stages in sequence, in ONE process: tests/verify.py holds the
frozen teacher / SD-VAE / detector, supplies step_2_runner's parent-counted net_eval callback, then
applies the ladder + horizon and writes reward.json. The in-run loop-test oracle (tests/loop_test_cli.py)
calls the very same verify.measure() AGENT-ONLY at the FULL verifier N and reports metric-level
feedback only. Roles are split exactly as the spec's grader contract: runner = execute-only,
scorer = trusted-metric-only, entrypoint = compose.
"""
