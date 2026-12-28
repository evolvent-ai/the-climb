# Visible data

The image build runs `generate_visible_cases.py` and installs 16 development
cases: two for each of the six structured profiles and two dense PSD profiles.
Each case contains the complete optimization problem. Planted optima, planting
seeds, multipliers, optimum values, score endpoints, and KKT certificates
remain private to the grader.

Structured cases use compact schema 4 and reconstruct their operators from
public, self-describing metadata. Dense controls store their realized matrix
factors. Both use the same profile definitions as the frozen private panel.
`evaluate.py` reports local objective and feasibility at solver checkpoints;
it cannot reconstruct private closure targets or the official AUC.

Loop-test and final use the same independently generated, frozen 32-case private
panel. The visible cases provide separate development examples.
