"""Independent-outcome CES-MEF synthetic stress test (Supplementary S19).

This is a common-label, *synthetic* test. It does not evaluate neurological
patient predictions, the native clinical runtime, or a clinical reporting gate.
Results are deterministic for the ten recorded seeds (20261217--20261226).

Run: python synthetic_stress_repeats.py
Outputs: results/synthetic_stress_repeats.csv and
         results/synthetic_stress_summary.csv
"""

import csv
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import digamma, expit
from sklearn.metrics import brier_score_loss

N_TRAIN = 8000
N_TEST = 8000
SEEDS = range(20261217, 20261227)
OUTPUT = Path(__file__).parent / "results"


def augrc(y, prediction, score):
    """Trapezoidal area of cumulative accepted errors / N over coverage.

    Ranking is decreasing in score, with the origin (0, 0) included.
    """
    n = len(y)
    order = np.argsort(-score, kind="mergesort")
    errors = ((prediction[order] >= 0.5) != y[order]).astype(float)
    generalized_risk = np.r_[0, np.cumsum(errors) / n]
    coverage = np.arange(n + 1) / n
    return float(np.trapezoid(generalized_risk, coverage))


def sample_cases(rng, n):
    y = rng.integers(0, 2, n)
    regime = rng.integers(0, 4, n)
    availability = np.ones((n, 3))
    quality = np.ones((n, 3))
    availability[regime == 1, 1:] = 0
    quality[regime == 2, 1:] = 0.2

    signal = np.full((n, 3), 1.5)
    noise_sd = np.full((n, 3), 1.3)
    signal[regime == 2, 1:] = 0.6
    noise_sd[regime == 2, 1:] = 3.2
    logits = (2 * y[:, None] - 1) * signal + rng.normal(size=(n, 3)) * noise_sd
    source_probability = expit(logits)
    source_probability[regime == 3] = 1 - source_probability[regime == 3]

    weight = availability * quality
    weighted_prediction = (weight * source_probability).sum(axis=1) / weight.sum(axis=1)
    equal_prediction = (availability * source_probability).sum(axis=1) / availability.sum(axis=1)
    available_fraction = availability.mean(axis=1)
    ec = weight.mean(axis=1)

    def entropy(p):
        p = np.clip(p, 1e-12, 1 - 1e-12)
        return -p * np.log(p) - (1 - p) * np.log1p(-p)

    conflict_numerator = np.zeros(n)
    conflict_denominator = np.zeros(n)
    for i, j in ((0, 1), (0, 2), (1, 2)):
        v = weight[:, i] * weight[:, j]
        js = (entropy((source_probability[:, i] + source_probability[:, j]) / 2)
              - (entropy(source_probability[:, i]) + entropy(source_probability[:, j])) / 2)
        conflict_numerator += v * js / np.log(2)
        conflict_denominator += v
    conflict = np.divide(conflict_numerator, conflict_denominator,
                         out=np.zeros(n), where=conflict_denominator > 0)
    ses = ec * (1 - conflict)
    return y, regime, weighted_prediction, equal_prediction, available_fraction, ec, ses


def beta_head(theta, dataset, discount):
    _, _, prediction, _, _, _, ses = dataset
    p = np.clip(prediction, 1e-10, 1 - 1e-10)
    x = np.log(p / (1 - p))
    design = np.column_stack((np.ones(len(p)), x))
    raw_evidence = np.logaddexp(0, design @ theta.reshape(2, 2))
    evidence = raw_evidence * (ses[:, None] if discount else 1)
    return 1 + evidence[:, 0], 1 + evidence[:, 1]


def fit_beta(train, discount):
    def loss(theta):
        alpha, beta = beta_head(theta, train, discount)
        y = train[0]
        return (np.mean(digamma(alpha + beta) - y * digamma(alpha)
                        - (1 - y) * digamma(beta))
                + 0.001 * np.sum(theta ** 2))

    result = minimize(loss, np.zeros(4), method="BFGS",
                      options={"gtol": 1e-6, "maxiter": 160})
    if not result.success:
        raise RuntimeError(f"Beta fit failed: {result.message}")
    return result.x


def one_seed(seed):
    rng = np.random.default_rng(seed)
    training = sample_cases(rng, N_TRAIN)
    testing = sample_cases(rng, N_TEST)
    y, regime, prediction, equal_prediction, availability, ec, ses = testing
    confidence = abs(prediction - 0.5) * 2
    row = {
        "seed": seed,
        "Brier_equal": brier_score_loss(y, equal_prediction),
        "Brier_quality": brier_score_loss(y, prediction),
        "AUGRC_confidence": augrc(y, prediction, confidence),
        "AUGRC_availability": augrc(y, prediction, availability),
        "AUGRC_EC": augrc(y, prediction, ec),
        "AUGRC_SES": augrc(y, prediction, ses),
    }
    for name, scaled in (("unscaled", False), ("SES_scaled", True)):
        theta = fit_beta(training, scaled)
        alpha, beta = beta_head(theta, testing, scaled)
        calibrated_prediction = alpha / (alpha + beta)
        uncertainty = 2 / (alpha + beta)
        gate = (uncertainty <= 0.8) & (ec >= 0.6) & (availability == 1)
        row[f"Brier_{name}"] = brier_score_loss(y, calibrated_prediction)
        row[f"gate_coverage_{name}"] = gate.mean()
        row[f"gate_error_{name}"] = ((calibrated_prediction[gate] >= 0.5) != y[gate]).mean()
        for k, label in enumerate(("ordinary", "missing", "degraded", "shared")):
            row[f"uncertainty_{name}_{label}"] = uncertainty[regime == k].mean()
    for k, label in enumerate(("ordinary", "missing", "degraded", "shared")):
        row[f"error_{label}"] = ((prediction[regime == k] >= 0.5) != y[regime == k]).mean()
    return row


def main():
    OUTPUT.mkdir(exist_ok=True)
    rows = [one_seed(seed) for seed in SEEDS]
    with (OUTPUT / "synthetic_stress_repeats.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    cols = [k for k in rows[0] if k != "seed"]
    summary = []
    for col in cols:
        values = np.array([r[col] for r in rows])
        summary.append({"metric": col, "mean": values.mean(),
                        "sample_sd": values.std(ddof=1), "repeats": len(values)})
    with (OUTPUT / "synthetic_stress_summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["metric", "mean", "sample_sd", "repeats"])
        writer.writeheader()
        writer.writerows(summary)
    print("Repeated-seed synthetic stress test (NOT clinical validation):")
    for item in summary:
        if item["metric"].startswith(("Brier", "AUGRC")):
            print(f"{item['metric']:24s} {item['mean']:.4f} +/- {item['sample_sd']:.4f}")
    print(f"Saved CSVs in {OUTPUT}")


if __name__ == "__main__":
    main()
