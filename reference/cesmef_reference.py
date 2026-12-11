"""Synthetic-only, non-clinical mathematical reference for selected CES-MEF equations.

This is NOT the Neurofusion production/runtime implementation. Only selected
CES-MEF evidence-accounting formulas are represented. No patient data.
"""
import math
from dataclasses import dataclass
from typing import Sequence

EPS = 1e-12

@dataclass(frozen=True)
class Source:
    name: str
    availability: int
    admissibility: float
    quality: float
    reliability: float
    ood: float
    age: float
    probability: float
    status: str = "AVAILABLE"

@dataclass(frozen=True)
class EvidenceResult:
    weights: tuple
    ec: float
    conflict: float
    ses: float
    uncertainty: float
    prediction: float
    active_count: int
    conflict_estimable: bool


def _clamp(x):
    return min(1.0, max(0.0, float(x)))


def js_binary(p, q):
    """Jensen-Shannon divergence of Bernoulli distributions, normalized by ln 2."""
    p, q = _clamp(p), _clamp(q)
    m = (p + q) / 2.0
    def kl(a, b):
        x = 0.0
        for v, w in ((a, b), (1.0 - a, 1.0 - b)):
            if v > 0.0:
                x += v * math.log(v / max(w, EPS))
        return x
    return _clamp((kl(p, m) + kl(q, m)) / (2.0 * math.log(2.0)))


def compute(sources: Sequence[Source], *, delta=1.0, alpha_q=1.0,
            alpha_r=1.0, alpha_o=1.0, temporal_penalty=1.0):
    """Core accounting: gates, normalized weights, JS conflict, EC, SES.

    A simple weighted local probability is used ONLY to demonstrate controlled
    reporting with identical predictions across methods. It is not the paper's
    learned latent projection, Beta evidence head, or neurological predictor.
    """
    if not sources:
        raise ValueError("sources must not be empty")
    gates, kappas, admissibilities, effective = [], [], [], []
    for s in sources:
        for value in (s.admissibility, s.quality, s.reliability, s.ood, s.probability):
            if not (0.0 <= value <= 1.0):
                raise ValueError("probability/metadata must be in [0,1]")
        if s.availability not in (0, 1) or s.age < 0:
            raise ValueError("invalid availability or age")
        usable = (s.availability == 1 and s.status in
                  ("AVAILABLE", "OOD_WARNING", "STALE_WARNING"))
        a = int(usable)
        kappa = (s.quality * s.reliability * math.exp(-alpha_o * s.ood) *
                 math.exp(-temporal_penalty * s.age))
        # Published gate: exp(eta) q^alpha_q r^alpha_r e^(-alpha_o*ood-lambda*age)
        gate = (a * s.admissibility * (s.quality ** alpha_q) *
                (s.reliability ** alpha_r) * math.exp(-alpha_o * s.ood) *
                math.exp(-temporal_penalty * s.age))
        gates.append(gate)
        kappas.append(kappa)
        admissibilities.append(s.admissibility)
        effective.append(a)
    total_gate = sum(gates)
    weights = tuple(g / (total_gate + EPS) for g in gates)
    denom = sum(admissibilities)
    ec = _clamp(sum(a * c * k for a, c, k in zip(effective, admissibilities, kappas)) /
                (denom + EPS))
    active = sum(1 for g in gates if g > EPS)
    numerator = 0.0
    pair_denominator = 0.0
    for i in range(len(sources)):
        for j in range(i + 1, len(sources)):
            pair_w = weights[i] * weights[j]
            pair_denominator += pair_w
            numerator += pair_w * js_binary(sources[i].probability, sources[j].probability)
    conflict_estimable = active >= 2 and pair_denominator > EPS
    conflict = _clamp(numerator / (pair_denominator + EPS)) if conflict_estimable else 0.0
    ses = ec * ((1.0 - conflict) ** delta)
    if total_gate > EPS:
        prediction = sum(w * s.probability for w, s in zip(weights, sources))
        prediction = _clamp(prediction)
    else:
        prediction = 0.5
    # Illustrative bounded uncertainty: no trained Beta/evidential head is used.
    uncertainty = _clamp(1.0 - ses)
    return EvidenceResult(weights, ec, conflict, ses, uncertainty, prediction,
                          active, conflict_estimable)
