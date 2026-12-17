CES-MEF CONTROLLED REPRODUCIBILITY ARCHIVE

This is the code archive referenced in the revised Main.tex. It is not
part of older GitHub release commit 0a3931e. Attach it as supplementary
material or publish it in a new versioned public repository commit.

These scripts do NOT use a patient-linked EEG/MRI/retinal dataset.
They verify the written mathematical formulas, synthetic behavior and
reported limitations.

From the folder containing these scripts (Python 3 with suitable wheels):

  python -m pip install -r requirements_synthetic_stress.txt
  python synthetic_benchmark.py
  python synthetic_stress_repeats.py
  python evidence_audit_certificate.py
  python generate_figures.py

The evidence audit CSV has independent columns for SES, missingness,
quality, reliability, distribution shift, staleness, disagreement and
numerical-stabilizer correction. It is the source for Table S2 and the
new Figure 1; it is not evidence that a clinical error cause is known.

Under the published 20,000-case synthetic test with seed 20261217,
the audit identity balanced with maximum absolute residual 6.66e-16.
The synthetic Beta and native benchmark findings include negative
results; they must not be interpreted as improved neurological accuracy.
