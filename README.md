# Paper 8 - CES-MEF reproducibility resources

**Public research code and derived results.**
This repository includes native CES-MEF fusion source, its reference
fixture, the independent benchmark implementation, and selected aggregate
results where the local project contained those items.

## Scientific limits

- Controlled fusion demonstrations test mathematics and status handling, not
  patient-level neurological diagnosis.
- Synthetic outcomes are generated from a latent Bernoulli process and a
  common predictor, not from SES.
- The EEG task is T1-versus-T2 _motor execution_. Two sensor-region EEG views
  came from ONE recording. Neither view is retinal or an independent modality.
- The real EEG benchmark uses six held-out participants and weak predictors;
  its results do not prove clinical multimodal performance.
- The simplified public reference repo is not interchangeable with native
  benchmarks. This candidate may contain only part of the full internal
  software and does not reproduce DFEW checkpoints automatically.
- GamER offsets remain unverified; its game-only result is confounded.

## Exact benchmark commands

Run from this repository's root with a Python environment containing numpy,
pandas, scipy, matplotlib, mne, and any dependencies declared by your own code.
Use trusted libraries/versions installed by your institution.

```
python paper8_independent_benchmark/RUN_PAPER8_EXPERIMENTS.py --mode preflight --project-root . --output-root benchmark_out
python paper8_independent_benchmark/RUN_PAPER8_EXPERIMENTS.py --mode synthetic --project-root . --output-root benchmark_out --n-synthetic 300 --bootstrap 100 --ablations
python paper8_independent_benchmark/RUN_PAPER8_EXPERIMENTS.py --mode eeg --project-root . --output-root benchmark_out --subjects 30 --bootstrap 100 --ablations
```

The EEG run needs official PhysioNet EEG Motor Movement/Imagery EDF files
on disk. Use its documented --eeg-data-dir and --download-eeg flags if
legitimate. DO NOT commit downloaded EDFs.

The initial copy manifest is historical:
it does not include files added in subsequent commits.
If Windows Application Control blocks PDF font processing, choose the
--png-compatible option when generating this COPY. It changes only exported
figure formats in the repository copy; core algorithms are unchanged.

## Data and licenses

- PhysioNet EEG Motor Movement/Imagery v1.0.0: 10.13026/C28G6P.
- GamER: 10.5281/zenodo.8191877. Timing convention unverified here.
- DFEW and IDRiD have their own provider terms. Do not copy their media.
- Check ownership, licensing, third-party code and dataset permission with
  your coauthors/institution BEFORE publishing. This package is not approval.
- No raw subject recordings, secrets, private checkpoints, or venv are
  intentionally included. Inspect every included file before any Git push.

## Reproduction and provenance

- Synthetic generator seed: 20261214; synthetic split seed: 20261221.
- EEG subject split seed: 612; bootstrap seed: 431; 100 resamples as published.
- Intervals from the original benchmark use the 2.5/97.5 percentiles.
- NATIVE_CORE_VERIFIED.json includes hashes and frozen probe values (local
  machine paths are stripped in this copy).
- The historical manifest records initial-copy hashes; use the Git commit ID to identify the published release.
- See the paper supplement for the full methods and statistical boundaries.

## Public reproducibility status

Verified from a fresh clone: 8/8 native-core unit tests,
native preflight, synthetic benchmark, and regeneration
of the measured risk-coverage figure and EEG participant audit.

The EEG figure is regenerated from exported predictions.
Full EEG retraining from raw PhysioNet recordings has not
been independently verified by these checks. DFEW
checkpoints and full DFEW reproduction are not included.

Publication of participant-level derived records remains
subject to applicable dataset terms and institutional approval.
## Public EEG adapter test fixture

The file outputs/eeg_service_v1_validation/sub-0092_service_contract.json contains synthetic dummy values only. Its filename is required by the original unit test. It is not a participant record or benchmark result.

## Reproduce the measured risk-coverage figure

Install numpy, pandas, and matplotlib, then run from the
repository root:

```powershell
python tools/PAPER8_PLOT_NATIVE_RESULTS.py `
  --synthetic-risk paper8_gamer_outputs/paper8_png_retry/run_20261215T145906Z/synthetic/risk_coverage_points.csv `
  --eeg-risk paper8_gamer_outputs/paper8_eeg_real_evaluation/run_20261215T150129Z/eeg_real_views/comparison/risk_coverage_points.csv `
  --eeg-rows derived_results/EEG_HELDOUT_PREDICTIONS_MINIMAL.csv `
  --output-dir reproduced_figures
```

This regenerates the risk-coverage figure and EEG
participant-level diagnostic table from exported results.
It does not retrain the EEG predictor.


## Manuscript Reproducibility Package

The `reproducibility/` directory contains additional computational materials accompanying the final CES-MEF manuscript and supplementary material.

These materials include:

- Synthetic benchmark experiments
- Repeated-seed stress experiments
- Mathematical evidence-audit verification
- Factor-resolved evidence deficit decomposition
- Scientific figure-generation scripts
- Numerical results in CSV format
- Pinned software dependencies
- Reproducibility instructions

The original CES-MEF core implementation and fusion equations remain unchanged.

The additional experiments support the mathematical verification, transparency, auditability, and reproducibility of the proposed framework. They do not constitute clinical validation.