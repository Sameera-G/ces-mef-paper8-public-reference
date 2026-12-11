# Reproducibility boundary

This standalone reference has deterministic seeds and standard-library-only tests. It is **not** a substitute for the original Neurofusion runtime, clinical training pipeline, frozen DFEW checkpoints, or previously reported Paper 8 experiment assets.

1. `python -m unittest discover -s tests -v`
2. `python -m experiments.synthetic_comparison --output outputs`
3. Compare `outputs/run_metadata.json` and CSV outputs to your recorded synthetic reference run.
4. Check `SHA256SUMS.txt` for files as shipped (including generated synthetic CSVs). If any file is regenerated, recompute its checksum before publication.

For exact paper reproduction, a separate authorized archive must provide original frozen inputs, executed implementation, environmental dependencies, and output manifests. Do not claim that this public reference reproduces unpublished/private results.
