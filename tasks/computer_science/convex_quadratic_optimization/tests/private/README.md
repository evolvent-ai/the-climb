# Private evaluation artifacts

The build loads release_panel_v3.json from the selected private archive
with mode 0600. The public panel identity is in the ladder specification.
The phase-specific roots generate separate feedback and final panels.
Each contains 32 cases and the corresponding KKT certificates.

The build stores the feedback cases in evaluation_cases/ and the final
cases in evaluation_cases_final/. The loader checks the compact structured
inputs, reconstructed coefficients, dense arrays and certificate digests.
The signed references use the final panel.
