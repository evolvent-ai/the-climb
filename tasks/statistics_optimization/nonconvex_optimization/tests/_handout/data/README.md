# Public development data

The image build generates 36 deterministic v7 instances here: two independent
examples from each dimension/axis-ratio/asymmetry cell. Dimensions are 640,
2,560, and 10,240; nominal axis ratios are 100 and 10,000; beta is 0, 0.2, or 0.5.
Their transformations are visible for diagnosis and public experimentation.

Loop-test and final evaluate the same separate fixed private panel, with identical
case bytes and optimizer seeds. Its 36 realizations are independently generated
from the public examples. The complete distribution and oracle are disclosed in
`landscapes.py`; `manifest.json` lists the public files generated at image build.
