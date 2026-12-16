"""
Paper 8 controlled extension experiments: observability + sheaf consistency.

PURPOSE
-------
This script does NOT retrain any model and does NOT change the existing
CES-MEF equations or previously reported results. It adds deterministic,
controlled mechanism tests for two proposed extensions:

1) Brain-state observability (control-theory inspired)
2) Global multimodal consistency (cellular-sheaf inspired)

The current CES-MEF outputs EC, K, and SES remain unchanged. An optional
extended diagnostic quantity is reported only as a controlled extension:

    SES_star = SES * O * exp(-gamma * C_sheaf)

where
    O        = normalized observability score in [0, 1]
    C_sheaf  = normalized sheaf inconsistency score in [0, 1]

IMPORTANT SCIENTIFIC BOUNDARY
-----------------------------
- The observability dynamics and modality measurement operators used here are
  synthetic mechanism-test settings, not patient-derived neurological models.
- The sheaf local vectors and restriction maps are synthetic mechanism-test
  settings, not patient-derived multimodal clinical states.
- These tests establish directional mathematical/software behavior only.
- They do NOT establish patient-level neurological accuracy, clinical utility,
  or medical-device validity.

RUN FROM PROJECT ROOT
---------------------
    python PAPER8_CESMEF_OBSERVABILITY_SHEAF_EXPERIMENTS.py

OUTPUTS
-------
    outputs/paper8/observability_sheaf_extension/
        extension_summary.json
        experiment1_observability_missingness.csv
        experiment2_redundancy_complementarity.csv
        experiment3_sheaf_consistency.csv
        experiment4_next_evidence.csv
        paper8_observability_sheaf_extension.pdf
        paper8_observability_sheaf_extension.png
        reproducibility_hash.txt

Dependencies: numpy, matplotlib (standard in the existing research environment).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import csv
import hashlib
import json
import math
from typing import Dict, Iterable, List, Sequence, Tuple

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


# -----------------------------------------------------------------------------
# Reproducibility / paths
# -----------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs" / "paper8" / "observability_sheaf_extension"
OUT.mkdir(parents=True, exist_ok=True)

EPS = 1.0e-12
GAMMA_SHEAF = 2.0
OBS_HORIZON = 4

# Publication-oriented rendering. No effect on numerical results.
mpl.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11.5,
    "axes.titlesize": 13.0,
    "axes.labelsize": 11.5,
    "xtick.labelsize": 10.0,
    "ytick.labelsize": 10.0,
    "legend.fontsize": 9.5,
    "lines.linewidth": 1.8,
    "lines.markersize": 6.0,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 600,
})


@dataclass(frozen=True)
class Source:
    name: str
    pi: float
    c: float
    q: float
    r: float
    u: float
    o: float
    dt: float = 0.0


# -----------------------------------------------------------------------------
# Existing frozen Paper 8 controlled inputs (unchanged)
# -----------------------------------------------------------------------------
SOURCES: Dict[str, Source] = {
    "EEG": Source("EEG", pi=0.72, c=1.00, q=0.92, r=0.86, u=0.18, o=0.05),
    "RET": Source("RET", pi=0.68, c=1.00, q=0.88, r=0.80, u=0.22, o=0.08),
    "MRI": Source("MRI", pi=0.75, c=1.00, q=0.95, r=0.90, u=0.15, o=0.03),
}

PAPER8_SOURCE_ORDER = ["EEG", "RET", "MRI"]


# -----------------------------------------------------------------------------
# Existing CES-MEF mechanism equations (replicated for verification only)
# -----------------------------------------------------------------------------
def _kl(p: np.ndarray, q: np.ndarray) -> float:
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    return float(np.sum(p * np.log((p + EPS) / (q + EPS))))


def js_binary(p: float, q: float) -> float:
    P = np.array([p, 1.0 - p], dtype=float)
    Q = np.array([q, 1.0 - q], dtype=float)
    M = 0.5 * (P + Q)
    return 0.5 * _kl(P, M) + 0.5 * _kl(Q, M)


def usable_factor(s: Source) -> float:
    # Existing controlled setting: alpha_o = 1, lambda * dt = 0.
    return s.q * s.r * math.exp(-s.o)


def ces_mef_metrics(active: Sequence[str]) -> Dict[str, float]:
    """Replicate the current Paper 8 controlled EC, K, SES calculations."""
    active = list(active)
    total_admissibility = sum(SOURCES[k].c for k in PAPER8_SOURCE_ORDER)

    kappa = {k: usable_factor(SOURCES[k]) for k in active}
    gate_sum = sum(SOURCES[k].c * kappa[k] for k in active)

    EC = gate_sum / (total_admissibility + EPS)

    if active:
        w_denom = sum(SOURCES[k].c * kappa[k] for k in active) + EPS
        weights = {
            k: SOURCES[k].c * kappa[k] / w_denom
            for k in active
        }
    else:
        weights = {}

    if len(active) < 2:
        K = 0.0
        conflict_estimable = False
    else:
        num = 0.0
        den = 0.0
        for i, a in enumerate(active):
            for b in active[i + 1:]:
                chi = js_binary(SOURCES[a].pi, SOURCES[b].pi) / math.log(2.0)
                pair_w = weights[a] * weights[b]
                num += pair_w * chi
                den += pair_w
        K = num / (den + EPS)
        conflict_estimable = True

    SES = EC * (1.0 - K)  # delta = 1.0 in the frozen controlled tests
    return {
        "EC": float(EC),
        "K": float(K),
        "SES": float(SES),
        "conflict_estimable": bool(conflict_estimable),
    }


# -----------------------------------------------------------------------------
# Controlled observability extension
# -----------------------------------------------------------------------------
# Synthetic 3-state LTI surrogate used only to test observability behavior.
# Each controlled source observes a different state direction. This is NOT a
# clinical mapping of EEG, retinal imaging, or MRI to these latent coordinates.
A_CTRL = np.diag([0.90, 0.80, 0.70])
C_CTRL: Dict[str, np.ndarray] = {
    "EEG": np.array([[1.0, 0.0, 0.0]], dtype=float),
    "RET": np.array([[0.0, 0.0, 1.0]], dtype=float),
    "MRI": np.array([[0.0, 1.0, 0.0]], dtype=float),
}


def observability_gramian(
    active: Sequence[str],
    C_map: Dict[str, np.ndarray],
    A: np.ndarray = A_CTRL,
    horizon: int = OBS_HORIZON,
) -> np.ndarray:
    n = A.shape[0]
    if not active:
        return np.zeros((n, n), dtype=float)

    C_stack = np.vstack([C_map[k] for k in active])
    CtC = C_stack.T @ C_stack

    W = np.zeros((n, n), dtype=float)
    A_power = np.eye(n, dtype=float)
    for _ in range(horizon):
        W += A_power.T @ CtC @ A_power
        A_power = A @ A_power
    return W


def logdet_i_plus(W: np.ndarray) -> float:
    sign, value = np.linalg.slogdet(np.eye(W.shape[0]) + W)
    if sign <= 0:
        raise RuntimeError("Unexpected non-positive determinant in observability metric.")
    return float(value)


W_FULL = observability_gramian(PAPER8_SOURCE_ORDER, C_CTRL)
OBS_REFERENCE_LOGDET = logdet_i_plus(W_FULL)


def observability_metrics(
    active: Sequence[str],
    C_map: Dict[str, np.ndarray] = C_CTRL,
    reference_logdet: float = OBS_REFERENCE_LOGDET,
) -> Dict[str, float]:
    W = observability_gramian(active, C_map)
    if not active:
        score = 0.0
    else:
        score = logdet_i_plus(W) / (reference_logdet + EPS)
        score = float(np.clip(score, 0.0, 1.0))

    rank = int(np.linalg.matrix_rank(W, tol=1e-10))
    rank_fraction = rank / W.shape[0]
    return {
        "O": score,
        "observability_rank": rank,
        "observability_rank_fraction": float(rank_fraction),
        "observability_logdet": logdet_i_plus(W),
    }


# -----------------------------------------------------------------------------
# Controlled cellular-sheaf consistency extension
# -----------------------------------------------------------------------------
# Each modality has a synthetic 2-D local state vector. Three pairwise overlap
# stalks compare different local coordinates. This gives a nontrivial cellular
# sheaf coboundary D_F. The sheaf Laplacian is L_F = D_F^T D_F.
#
# Restrictions:
#   EEG--RET : compare coordinate 1 of EEG with coordinate 1 of RET
#   RET--MRI : compare coordinate 2 of RET with coordinate 1 of MRI
#   EEG--MRI : compare coordinate 2 of EEG with coordinate 2 of MRI
#
# These coordinates are synthetic mechanism-test quantities only.
SHEAF_KEYS = ["EEG", "RET", "MRI"]
SHEAF_LOCAL_DIM = 2

SHEAF_EDGE_SPECS = [
    (
        "EEG", "RET",
        np.array([[1.0, 0.0]], dtype=float),
        np.array([[1.0, 0.0]], dtype=float),
    ),
    (
        "RET", "MRI",
        np.array([[0.0, 1.0]], dtype=float),
        np.array([[1.0, 0.0]], dtype=float),
    ),
    (
        "EEG", "MRI",
        np.array([[0.0, 1.0]], dtype=float),
        np.array([[0.0, 1.0]], dtype=float),
    ),
]


def sheaf_coboundary(keys: Sequence[str]) -> np.ndarray:
    keys = list(keys)
    index = {k: i for i, k in enumerate(keys)}

    rows: List[np.ndarray] = []
    for a, b, R_a, R_b in SHEAF_EDGE_SPECS:
        if a not in index or b not in index:
            continue
        row = np.zeros((1, len(keys) * SHEAF_LOCAL_DIM), dtype=float)
        ia = index[a] * SHEAF_LOCAL_DIM
        ib = index[b] * SHEAF_LOCAL_DIM
        row[:, ia:ia + SHEAF_LOCAL_DIM] = R_a
        row[:, ib:ib + SHEAF_LOCAL_DIM] = -R_b
        rows.append(row)

    if not rows:
        return np.zeros((0, len(keys) * SHEAF_LOCAL_DIM), dtype=float)
    return np.vstack(rows)


def sheaf_inconsistency(local_vectors: Dict[str, np.ndarray]) -> Dict[str, float]:
    keys = [k for k in SHEAF_KEYS if k in local_vectors]
    if len(keys) < 2:
        return {
            "C_sheaf": 0.0,
            "sheaf_energy": 0.0,
            "sheaf_estimable": False,
            "sheaf_edge_count": 0,
        }

    D = sheaf_coboundary(keys)
    if D.shape[0] == 0:
        return {
            "C_sheaf": 0.0,
            "sheaf_energy": 0.0,
            "sheaf_estimable": False,
            "sheaf_edge_count": 0,
        }

    x = np.concatenate([np.asarray(local_vectors[k], dtype=float) for k in keys])
    L = D.T @ D
    energy = float(x.T @ L @ x)
    norm = float(x.T @ x)
    lambda_max = float(np.linalg.eigvalsh(L).max())

    # Bounded normalized Rayleigh quotient in [0,1].
    score = energy / (lambda_max * norm + EPS)
    score = float(np.clip(score, 0.0, 1.0))

    return {
        "C_sheaf": score,
        "sheaf_energy": energy,
        "sheaf_estimable": True,
        "sheaf_edge_count": int(D.shape[0]),
    }


CONSISTENT_LOCAL = {
    "EEG": np.array([0.80, 0.40], dtype=float),
    "RET": np.array([0.80, 0.60], dtype=float),
    "MRI": np.array([0.60, 0.40], dtype=float),
}

INCONSISTENT_LOCAL = {
    "EEG": np.array([0.80, 0.40], dtype=float),
    "RET": np.array([0.80, 0.60], dtype=float),
    "MRI": np.array([0.60, 2.00], dtype=float),
}


def ses_star(SES: float, O: float, C_sheaf: float, gamma: float = GAMMA_SHEAF) -> float:
    return float(SES * O * math.exp(-gamma * C_sheaf))


# -----------------------------------------------------------------------------
# Output helpers
# -----------------------------------------------------------------------------
def write_csv(path: Path, rows: Sequence[Dict[str, object]], columns: Sequence[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(columns))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in columns})


def canonical_json_bytes(obj: object) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def round_metrics(row: Dict[str, object], digits: int = 8) -> Dict[str, object]:
    out: Dict[str, object] = {}
    for k, v in row.items():
        if isinstance(v, (float, np.floating)):
            out[k] = round(float(v), digits)
        elif isinstance(v, (int, np.integer)):
            out[k] = int(v)
        else:
            out[k] = v
    return out


# -----------------------------------------------------------------------------
# Experiment 1: source removal and observability
# -----------------------------------------------------------------------------
missingness_conditions = [
    ("3 sources available", ["EEG", "RET", "MRI"]),
    ("MRI missing", ["EEG", "RET"]),
    ("RET + MRI missing", ["EEG"]),
    ("All missing", []),
]

exp1: List[Dict[str, object]] = []
for label, active in missingness_conditions:
    ces = ces_mef_metrics(active)
    obs = observability_metrics(active)

    local = {k: CONSISTENT_LOCAL[k] for k in active if k in CONSISTENT_LOCAL}
    sh = sheaf_inconsistency(local)

    row = {
        "condition": label,
        "active_sources": "+".join(active) if active else "NONE",
        **ces,
        **obs,
        **sh,
    }
    row["SES_star"] = ses_star(row["SES"], row["O"], row["C_sheaf"])
    exp1.append(round_metrics(row))


# -----------------------------------------------------------------------------
# Experiment 2: redundant vs complementary added evidence
# -----------------------------------------------------------------------------
# Both candidates use identical evidence metadata, so they add the same EC.
# Their measurement operators differ: one repeats EEG's direction, while the
# other adds a new state direction. This isolates observability/complementarity.
SYN_KAPPA = usable_factor(SOURCES["EEG"])
SYN_DENOM = 3.0  # fixed controlled reference admissibility mass

C_CANDIDATE = {
    "EEG": C_CTRL["EEG"],
    "REDUNDANT": C_CTRL["EEG"].copy(),
    "COMPLEMENTARY": C_CTRL["MRI"].copy(),
    "REFERENCE_THIRD": C_CTRL["RET"].copy(),
}

W_CAND_REFERENCE = observability_gramian(
    ["EEG", "COMPLEMENTARY", "REFERENCE_THIRD"],
    C_CANDIDATE,
)
CAND_REF_LOGDET = logdet_i_plus(W_CAND_REFERENCE)

exp2: List[Dict[str, object]] = []
for label, active in [
    ("EEG only", ["EEG"]),
    ("EEG + redundant source", ["EEG", "REDUNDANT"]),
    ("EEG + complementary source", ["EEG", "COMPLEMENTARY"]),
]:
    active_count = len(active)
    EC_controlled = (active_count * SYN_KAPPA) / SYN_DENOM
    obs = observability_metrics(active, C_CANDIDATE, CAND_REF_LOGDET)
    exp2.append(round_metrics({
        "condition": label,
        "active_sources": "+".join(active),
        "EC_controlled": EC_controlled,
        **obs,
    }))


# -----------------------------------------------------------------------------
# Experiment 3: sheaf global consistency while current CES-MEF metrics are fixed
# -----------------------------------------------------------------------------
base_ces = ces_mef_metrics(PAPER8_SOURCE_ORDER)
base_obs = observability_metrics(PAPER8_SOURCE_ORDER)

exp3: List[Dict[str, object]] = []
for label, local_vectors in [
    ("Globally consistent local states", CONSISTENT_LOCAL),
    ("Latent global inconsistency", INCONSISTENT_LOCAL),
]:
    sh = sheaf_inconsistency(local_vectors)
    row = {
        "condition": label,
        **base_ces,
        **base_obs,
        **sh,
    }
    row["SES_star"] = ses_star(row["SES"], row["O"], row["C_sheaf"])
    exp3.append(round_metrics(row))


# -----------------------------------------------------------------------------
# Experiment 4: observability-driven next-evidence ranking
# -----------------------------------------------------------------------------
baseline_obs = observability_metrics(["EEG"], C_CANDIDATE, CAND_REF_LOGDET)["O"]
exp4: List[Dict[str, object]] = []
for candidate in ["REDUNDANT", "COMPLEMENTARY"]:
    O_new = observability_metrics(["EEG", candidate], C_CANDIDATE, CAND_REF_LOGDET)["O"]
    exp4.append(round_metrics({
        "candidate": candidate,
        "baseline_O": baseline_obs,
        "O_after_candidate": O_new,
        "delta_O": O_new - baseline_obs,
        "equal_cost_assumption": True,
        "rank_by_delta_O": 0,
    }))

exp4 = sorted(exp4, key=lambda r: float(r["delta_O"]), reverse=True)
for rank, row in enumerate(exp4, start=1):
    row["rank_by_delta_O"] = rank


# -----------------------------------------------------------------------------
# Assertions: controlled behavior expected before any paper use
# -----------------------------------------------------------------------------
# Existing Paper 8 values must reproduce.
assert abs(float(exp1[0]["EC"]) - 0.74407252) < 1e-7
assert abs(float(exp1[0]["SES"]) - 0.74248076) < 1e-7
assert abs(float(exp1[1]["EC"]) - 0.46749554) < 1e-7
assert abs(float(exp1[1]["SES"]) - 0.46685285) < 1e-7
assert abs(float(exp1[2]["EC"]) - 0.25087091) < 1e-7
assert float(exp1[3]["EC"]) < 1e-10

# Observability must fall with source removal in this controlled design.
O_seq = [float(r["O"]) for r in exp1]
assert O_seq[0] > O_seq[1] > O_seq[2] > O_seq[3]

# Redundant and complementary candidates add the same controlled EC, but the
# complementary candidate must produce a larger observability gain.
assert abs(float(exp2[1]["EC_controlled"]) - float(exp2[2]["EC_controlled"])) < 1e-10
assert float(exp2[2]["O"]) > float(exp2[1]["O"])

# Existing EC/K/SES stay fixed in the sheaf experiment while C_sheaf changes.
assert abs(float(exp3[0]["EC"]) - float(exp3[1]["EC"])) < 1e-10
assert abs(float(exp3[0]["K"]) - float(exp3[1]["K"])) < 1e-10
assert abs(float(exp3[0]["SES"]) - float(exp3[1]["SES"])) < 1e-10
assert float(exp3[1]["C_sheaf"]) > float(exp3[0]["C_sheaf"])
assert float(exp3[1]["SES_star"]) < float(exp3[0]["SES_star"])

# Next-evidence ranking should prefer the complementary source under equal cost.
assert exp4[0]["candidate"] == "COMPLEMENTARY"


# -----------------------------------------------------------------------------
# Save tables
# -----------------------------------------------------------------------------
write_csv(
    OUT / "experiment1_observability_missingness.csv",
    exp1,
    [
        "condition", "active_sources", "EC", "K", "SES",
        "conflict_estimable", "O", "observability_rank",
        "observability_rank_fraction", "observability_logdet",
        "C_sheaf", "sheaf_energy", "sheaf_estimable",
        "sheaf_edge_count", "SES_star",
    ],
)

write_csv(
    OUT / "experiment2_redundancy_complementarity.csv",
    exp2,
    [
        "condition", "active_sources", "EC_controlled", "O",
        "observability_rank", "observability_rank_fraction",
        "observability_logdet",
    ],
)

write_csv(
    OUT / "experiment3_sheaf_consistency.csv",
    exp3,
    [
        "condition", "EC", "K", "SES", "O", "C_sheaf",
        "sheaf_energy", "sheaf_estimable", "sheaf_edge_count", "SES_star",
    ],
)

write_csv(
    OUT / "experiment4_next_evidence.csv",
    exp4,
    [
        "rank_by_delta_O", "candidate", "baseline_O", "O_after_candidate",
        "delta_O", "equal_cost_assumption",
    ],
)


summary = {
    "scientific_boundary": {
        "patient_linked_neurological_validation": False,
        "model_retraining": False,
        "controlled_mechanism_test_only": True,
        "existing_ces_mef_equations_changed": False,
        "existing_reported_results_changed": False,
    },
    "parameters": {
        "gamma_sheaf": GAMMA_SHEAF,
        "observability_horizon": OBS_HORIZON,
        "A_ctrl": A_CTRL.tolist(),
        "C_ctrl": {k: v.tolist() for k, v in C_CTRL.items()},
        "consistent_local_vectors": {k: v.tolist() for k, v in CONSISTENT_LOCAL.items()},
        "inconsistent_local_vectors": {k: v.tolist() for k, v in INCONSISTENT_LOCAL.items()},
    },
    "experiment1_missingness": exp1,
    "experiment2_redundancy_complementarity": exp2,
    "experiment3_sheaf_consistency": exp3,
    "experiment4_next_evidence": exp4,
}

summary_path = OUT / "extension_summary.json"
summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")


# -----------------------------------------------------------------------------
# Figure: 3 panels in one publication-ready vector PDF
# -----------------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.5), constrained_layout=True)

# Panel A: source removal
ax = axes[0]
x = np.arange(len(exp1))
ax.plot(x, [float(r["EC"]) for r in exp1], marker="o", linestyle="-", label="EC")
ax.plot(x, [float(r["SES"]) for r in exp1], marker="s", linestyle="--", label="SES")
ax.plot(x, [float(r["O"]) for r in exp1], marker="^", linestyle="-.", label="Observability O")
ax.set_title("Coverage, sufficiency, and observability")
ax.set_ylabel("Normalized score")
ax.set_xticks(x)
ax.set_xticklabels(["3 sources", "MRI missing", "EEG only", "All missing"], rotation=18, ha="right")
ax.set_ylim(-0.03, 1.05)
ax.grid(True, alpha=0.22)
ax.legend(frameon=True)

# Panel B: redundancy vs complementarity
ax = axes[1]
x2 = np.arange(len(exp2))
ax.plot(x2, [float(r["EC_controlled"]) for r in exp2], marker="o", linestyle="-", label="Controlled EC")
ax.plot(x2, [float(r["O"]) for r in exp2], marker="s", linestyle="--", label="Observability O")
ax.set_title("Redundancy vs complementarity")
ax.set_ylabel("Normalized score")
ax.set_xticks(x2)
ax.set_xticklabels(["EEG only", "+ redundant", "+ complementary"], rotation=18, ha="right")
ax.set_ylim(-0.03, 1.05)
ax.grid(True, alpha=0.22)
ax.legend(frameon=True)

# Panel C: sheaf consistency
ax = axes[2]
x3 = np.arange(len(exp3))
width = 0.25
ax.bar(x3 - width, [float(r["K"]) for r in exp3], width=width, label="Pairwise conflict K")
ax.bar(x3, [float(r["C_sheaf"]) for r in exp3], width=width, label="Sheaf inconsistency")
ax.bar(x3 + width, [float(r["SES_star"]) for r in exp3], width=width, label="Extended SES*")
ax.set_title("Global consistency adds information")
ax.set_ylabel("Score")
ax.set_xticks(x3)
ax.set_xticklabels(["Consistent", "Latent inconsistency"], rotation=12, ha="right")
ax.set_ylim(-0.03, 0.82)
ax.grid(True, axis="y", alpha=0.22)
ax.legend(frameon=True)

fig.suptitle("Controlled CES-MEF observability and sheaf-consistency extension", fontsize=14.0)
fig.savefig(OUT / "paper8_observability_sheaf_extension.pdf", bbox_inches="tight", pad_inches=0.04)
fig.savefig(OUT / "paper8_observability_sheaf_extension.png", dpi=600, bbox_inches="tight", pad_inches=0.04)
plt.close(fig)


# -----------------------------------------------------------------------------
# Reproducibility hash over all numerical results and controlled parameters
# -----------------------------------------------------------------------------
hash_payload = canonical_json_bytes(summary)
sha256 = hashlib.sha256(hash_payload).hexdigest()
(OUT / "reproducibility_hash.txt").write_text(
    "SHA256(extension_summary canonical JSON): " + sha256 + "\n",
    encoding="utf-8",
)


# -----------------------------------------------------------------------------
# Console summary for copy/paste back into ChatGPT / paper workflow
# -----------------------------------------------------------------------------
print("=" * 78)
print("PAPER 8 - CONTROLLED OBSERVABILITY + SHEAF EXTENSION")
print("=" * 78)
print("Existing CES-MEF equations changed : NO")
print("Existing Paper 8 results changed   : NO")
print("Model retraining                   : NO")
print("Patient-linked clinical validation : NO")
print("Controlled mechanism tests only    : YES")
print()

print("[Experiment 1] Missingness + observability")
for r in exp1:
    print(
        f"  {r['condition']:<22} "
        f"EC={float(r['EC']):.4f}  SES={float(r['SES']):.4f}  "
        f"O={float(r['O']):.4f}  SES*={float(r['SES_star']):.4f}"
    )
print()

print("[Experiment 2] Equal-coverage redundancy vs complementarity")
for r in exp2:
    print(
        f"  {r['condition']:<28} "
        f"EC_ctrl={float(r['EC_controlled']):.4f}  O={float(r['O']):.4f}  "
        f"rank={int(r['observability_rank'])}"
    )
print()

print("[Experiment 3] Sheaf consistency at fixed current CES-MEF outputs")
for r in exp3:
    print(
        f"  {r['condition']:<31} "
        f"K={float(r['K']):.4f}  C_sheaf={float(r['C_sheaf']):.4f}  "
        f"SES={float(r['SES']):.4f}  SES*={float(r['SES_star']):.4f}"
    )
print()

print("[Experiment 4] Observability-driven next evidence")
for r in exp4:
    print(
        f"  rank {int(r['rank_by_delta_O'])}: {r['candidate']:<14} "
        f"delta_O={float(r['delta_O']):.4f}  O_after={float(r['O_after_candidate']):.4f}"
    )
print()

print(f"Output directory: {OUT}")
print(f"Reproducibility SHA256: {sha256}")
for p in sorted(OUT.iterdir()):
    print(f"  {p.name}")
