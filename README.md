# CES-MEF: public synthetic reference and reproducibility examples

**Status:** small public educational/methodological reference, **not** the full Neurofusion system.

This repository provides a clean-room, standalone re-expression of selected equations in the CES-MEF paper: modality availability, admissibility, quality/reliability gating, normalized weights, Jensen--Shannon conflict, Evidence Coverage (EC), and State Evidence Sufficiency (SES). It adds transparent synthetic baseline, ablation, and sensitivity demonstrations.

## What this repository DOES NOT contain

- No original private CES-MEF/Neurofusion source-code files or trained clinical neurological models.
- No original frozen Paper 8 experiment outputs, DFEW/IDRiD datasets, facial/retinal checkpoints, patient data, caregiver questionnaires, or HRQoL survey-response records.
- No clinical diagnostic system; no validation of brain-state predictions, medical efficacy, SES-based clinical abstention, or patient outcomes.
- No claimed reproduction of the published CES-MEF experiment numbers unless independently verified against original frozen artifacts.

## Quick start (Python 3.9+, no external dependencies)

```bash
python -m unittest discover -s tests -v
python -m experiments.synthetic_comparison --output outputs
```

Generated files in `outputs/` (included in the generated ZIP and eligible for GitHub publication after review):
- `synthetic_baseline_comparison.csv`: policies at validation-selected coverage thresholds on a **different synthetic test set**.
- `synthetic_ablation_sensitivity.csv`: metadata- and hyperparameter-sensitivity on identical synthetic inputs.
- `run_metadata.json`: seeds and interpretation boundaries.

The comparison is an **illustration**, not evidence of clinical benefit. All reporting policies use the **same simple weighted local-probability prediction**, not the complete CES-MEF neural embedding or Beta evidence head. The synthetic binary reference label is independently generated; it is not patient-derived. Some scenario design choices may favor one policy, so results should not be described as general superiority.

## Reference mechanics

`reference/cesmef_reference.py` implements the selected mathematical contract using `Source` and `compute`:

```text
kappa_m = q_m r_m exp(-alpha_o o_m) exp(-lambda age_m)
g_m = availability_m admissibility_m q_m^alpha_q r_m^alpha_r exp(-alpha_o o_m - lambda age_m)
w_m = g_m / (sum_j g_j + epsilon)
EC = sum_m availability_m admissibility_m kappa_m / (sum_m admissibility_m + epsilon)
K = sum_{m<n} w_m w_n JS(P_m,P_n)/log(2) / (sum_{m<n} w_m w_n + epsilon)
SES = EC (1 - K)^delta
```

The simple example uses eta_m = 0 and a fixed lambda in the gate. If conflict cannot be estimated (fewer than two active admissible sources), `conflict_estimable=False`; numerical K=0 must **not** be reported as evidence of agreement.

The `uncertainty` field in this public example is **only** `1 - SES` as a descriptive demonstration. It is **not** the paper's Beta evidential uncertainty or validated neural prediction; do not cite it as such.

## Research manuscript use

The existence of this reference code can support a **limited code-availability statement** after the repository is made public and tested. It cannot support claims of full reproduction of the paper's results, or comparisons with real medical AI baselines. If additional synthetic comparison results are incorporated into a manuscript, disclose the simulated data-generating process, validation/test split, policies, and limitations, and do not call them clinical validation.

See `PUBLIC_RELEASE_CHECKLIST.md` before publication. Add an appropriate software LICENSE after confirming ownership and permission; no license is automatically granted.
