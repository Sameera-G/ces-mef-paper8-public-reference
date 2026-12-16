from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .contracts import (
    BRAIN_STATE_ORDER,
    FusionModalityContract,
)


EPS = 1e-8


@dataclass(frozen=True)
class FusionParameters:
    """
    Mathematical parameters for one CES-MEF fusion run.

    eta:
        modality x state baseline log-gates.

    clinical_admissibility:
        c_md in [0,1].

    temporal_lambda:
        lambda_md >= 0.

    alpha_q:
        global quality coefficient.

    alpha_r:
        global reliability coefficient.

    alpha_o:
        global OOD penalty.

    conflict_delta:
        SES conflict exponent.
    """

    eta: np.ndarray
    clinical_admissibility: np.ndarray
    temporal_lambda: np.ndarray

    alpha_q: float = 1.0
    alpha_r: float = 1.0
    alpha_o: float = 1.0
    conflict_delta: float = 1.0

    def validate(
        self,
        n_modalities: int,
    ) -> None:

        n_states = len(
            BRAIN_STATE_ORDER
        )

        expected = (
            n_modalities,
            n_states,
        )

        for name in (
            "eta",
            "clinical_admissibility",
            "temporal_lambda",
        ):

            arr = np.asarray(
                getattr(
                    self,
                    name,
                ),
                dtype=float,
            )

            if arr.shape != expected:
                raise ValueError(
                    f"{name} must have shape {expected}, "
                    f"got {arr.shape}"
                )

            if not np.all(
                np.isfinite(
                    arr
                )
            ):
                raise ValueError(
                    f"{name} contains non-finite values"
                )

        c = np.asarray(
            self.clinical_admissibility,
            dtype=float,
        )

        if np.any(
            c < 0.0
        ) or np.any(
            c > 1.0
        ):
            raise ValueError(
                "clinical_admissibility must be in [0,1]"
            )

        lam = np.asarray(
            self.temporal_lambda,
            dtype=float,
        )

        if np.any(
            lam < 0.0
        ):
            raise ValueError(
                "temporal_lambda must be >= 0"
            )

        if float(
            self.alpha_o
        ) < 0.0:
            raise ValueError(
                "alpha_o must be >= 0"
            )

        if float(
            self.conflict_delta
        ) < 0.0:
            raise ValueError(
                "conflict_delta must be >= 0"
            )


@dataclass(frozen=True)
class StateFusionResult:

    state_dimension: str

    active_modalities: tuple[str, ...]

    gate_values: np.ndarray
    contribution_weights: np.ndarray

    conflict_value: float
    conflict_status: str

    evidence_coverage: float
    evidence_sufficiency: float

    fused_latent: np.ndarray | None


def _binary_distribution(
    probability: float,
) -> np.ndarray:

    p = float(
        probability
    )

    if not (
        0.0
        <= p
        <= 1.0
    ):
        raise ValueError(
            "probability must be in [0,1]"
        )

    return np.asarray(
        [
            p,
            1.0 - p,
        ],
        dtype=float,
    )


def normalized_jsd_binary(
    p_a: float,
    p_b: float,
    *,
    eps: float = EPS,
) -> float:
    """
    Jensen-Shannon divergence between two binary
    probability vectors, normalized by log(2).

    Result is bounded to [0,1].
    """

    a = _binary_distribution(
        p_a
    )

    b = _binary_distribution(
        p_b
    )

    m = 0.5 * (
        a + b
    )

    def kl(
        x: np.ndarray,
        y: np.ndarray,
    ) -> float:

        x_safe = np.clip(
            x,
            eps,
            1.0,
        )

        y_safe = np.clip(
            y,
            eps,
            1.0,
        )

        return float(
            np.sum(
                x_safe
                *
                np.log(
                    x_safe
                    /
                    y_safe
                )
            )
        )

    jsd = 0.5 * (
        kl(
            a,
            m,
        )
        +
        kl(
            b,
            m,
        )
    )

    normalized = (
        jsd
        /
        np.log(
            2.0
        )
    )

    return float(
        np.clip(
            normalized,
            0.0,
            1.0,
        )
    )


def compute_state_fusion(
    contracts: Sequence[
        FusionModalityContract
    ],
    parameters: FusionParameters,
    state_dimension: str,
    *,
    projected_latents: Sequence[
        np.ndarray
    ] | None = None,
    eps: float = EPS,
) -> StateFusionResult:
    """
    Compute CES-MEF gate, contribution weights,
    conflict, EC, SES, and optional fused latent
    for one brain-state dimension.

    Missing temporal age is handled neutrally:
    exp(-lambda * Delta_t) = 1 when Delta_t is
    unavailable.

    This does NOT claim the evidence is fresh.
    The unavailable temporal status remains part
    of the modality contract/provenance.
    """

    if state_dimension not in (
        BRAIN_STATE_ORDER
    ):
        raise ValueError(
            f"Unknown state: {state_dimension}"
        )

    if len(
        contracts
    ) < 1:
        raise ValueError(
            "At least one modality contract is required"
        )

    for contract in contracts:
        contract.validate()

    n_modalities = len(
        contracts
    )

    parameters.validate(
        n_modalities
    )

    state_index = (
        BRAIN_STATE_ORDER.index(
            state_dimension
        )
    )

    eta = np.asarray(
        parameters.eta,
        dtype=float,
    )

    c = np.asarray(
        parameters.clinical_admissibility,
        dtype=float,
    )

    lambdas = np.asarray(
        parameters.temporal_lambda,
        dtype=float,
    )

    gates = np.zeros(
        n_modalities,
        dtype=float,
    )

    coverage_terms = np.zeros(
        n_modalities,
        dtype=float,
    )

    active_mask = np.zeros(
        n_modalities,
        dtype=bool,
    )

    probabilities = np.full(
        n_modalities,
        np.nan,
        dtype=float,
    )

    active_names = []

    for m, contract in enumerate(
        contracts
    ):

        supported = int(
            contract.prediction_mask[
                state_index
            ]
        )

        available = int(
            contract.availability
        )

        admissibility = float(
            c[
                m,
                state_index,
            ]
        )

        active = bool(
            supported == 1
            and
            available == 1
            and
            admissibility > 0.0
        )

        if not active:
            continue

        q = float(
            contract.quality
        )

        r = float(
            contract.reliability[
                state_index
            ]
        )

        o = float(
            contract.ood_score
        )

        pi = float(
            contract.local_probabilities[
                state_index
            ]
        )

        if contract.temporal_age_available:

            delta_t = float(
                contract.temporal_age
            )

        else:

            delta_t = 0.0

        log_gate = (
            float(
                eta[
                    m,
                    state_index,
                ]
            )
            +
            float(
                parameters.alpha_q
            )
            *
            np.log(
                q + eps
            )
            +
            float(
                parameters.alpha_r
            )
            *
            np.log(
                r + eps
            )
            -
            float(
                parameters.alpha_o
            )
            *
            o
            -
            float(
                lambdas[
                    m,
                    state_index,
                ]
            )
            *
            delta_t
        )

        gate = (
            available
            *
            admissibility
            *
            np.exp(
                log_gate
            )
        )

        temporal_factor = np.exp(
            -
            float(
                lambdas[
                    m,
                    state_index,
                ]
            )
            *
            delta_t
        )

        coverage_term = (
            available
            *
            admissibility
            *
            q
            *
            r
            *
            np.exp(
                -
                float(
                    parameters.alpha_o
                )
                *
                o
            )
            *
            temporal_factor
        )

        gates[
            m
        ] = float(
            gate
        )

        coverage_terms[
            m
        ] = float(
            coverage_term
        )

        probabilities[
            m
        ] = pi

        active_mask[
            m
        ] = True

        active_names.append(
            contract.modality
        )

    gate_sum = float(
        np.sum(
            gates
        )
    )

    if gate_sum > eps:

        weights = (
            gates
            /
            (
                gate_sum
                +
                eps
            )
        )

    else:

        weights = np.zeros(
            n_modalities,
            dtype=float,
        )

    active_indices = np.flatnonzero(
        active_mask
    )

    if active_indices.size < 2:

        conflict = 0.0

        conflict_status = (
            "NOT_ESTIMABLE"
        )

    else:

        numerator = 0.0
        denominator = 0.0

        for ii in range(
            active_indices.size
        ):

            m = int(
                active_indices[
                    ii
                ]
            )

            for jj in range(
                ii + 1,
                active_indices.size,
            ):

                n = int(
                    active_indices[
                        jj
                    ]
                )

                pair_weight = (
                    weights[
                        m
                    ]
                    *
                    weights[
                        n
                    ]
                )

                pair_conflict = (
                    normalized_jsd_binary(
                        probabilities[
                            m
                        ],
                        probabilities[
                            n
                        ],
                        eps=eps,
                    )
                )

                numerator += (
                    pair_weight
                    *
                    pair_conflict
                )

                denominator += (
                    pair_weight
                )

        if denominator > eps:

            conflict = float(
                numerator
                /
                (
                    denominator
                    +
                    eps
                )
            )

        else:

            conflict = 0.0

        conflict = float(
            np.clip(
                conflict,
                0.0,
                1.0,
            )
        )

        conflict_status = (
            "ESTIMATED"
        )

    denominator_ec = float(
        np.sum(
            c[
                :,
                state_index,
            ]
        )
    )

    if denominator_ec > eps:

        ec = float(
            np.sum(
                coverage_terms
            )
            /
            (
                denominator_ec
                +
                eps
            )
        )

    else:

        ec = 0.0

    ec = float(
        np.clip(
            ec,
            0.0,
            1.0,
        )
    )

    ses = float(
        ec
        *
        (
            1.0
            -
            conflict
        )
        **
        float(
            parameters.conflict_delta
        )
    )

    ses = float(
        np.clip(
            ses,
            0.0,
            1.0,
        )
    )

    fused_latent = None

    if projected_latents is not None:

        if len(
            projected_latents
        ) != n_modalities:
            raise ValueError(
                "projected_latents length must equal modality count"
            )

        dimensions = {
            np.asarray(
                z,
                dtype=float,
            ).shape
            for z in projected_latents
        }

        if len(
            dimensions
        ) != 1:
            raise ValueError(
                "All projected latents must share one shape"
            )

        target_shape = next(
            iter(
                dimensions
            )
        )

        if len(
            target_shape
        ) != 1:
            raise ValueError(
                "Projected latents must be one-dimensional"
            )

        fused_latent = np.zeros(
            target_shape,
            dtype=float,
        )

        for m in range(
            n_modalities
        ):

            fused_latent += (
                weights[
                    m
                ]
                *
                np.asarray(
                    projected_latents[
                        m
                    ],
                    dtype=float,
                )
            )

    return StateFusionResult(
        state_dimension=
            state_dimension,

        active_modalities=
            tuple(
                active_names
            ),

        gate_values=
            gates,

        contribution_weights=
            weights,

        conflict_value=
            conflict,

        conflict_status=
            conflict_status,

        evidence_coverage=
            ec,

        evidence_sufficiency=
            ses,

        fused_latent=
            fused_latent,
    )


def evidential_output_from_raw_evidence(
    raw_positive_evidence: float,
    raw_negative_evidence: float,
    evidence_sufficiency: float,
) -> dict[str, float]:
    """
    CES-MEF evidential output equation.

    This function consumes raw evidence values.

    It does NOT learn or invent an evidential head.
    A future trained head may provide the raw values.
    """

    raw_pos = max(
        float(
            raw_positive_evidence
        ),
        0.0,
    )

    raw_neg = max(
        float(
            raw_negative_evidence
        ),
        0.0,
    )

    ses = float(
        np.clip(
            evidence_sufficiency,
            0.0,
            1.0,
        )
    )

    e_pos = (
        ses
        *
        raw_pos
    )

    e_neg = (
        ses
        *
        raw_neg
    )

    alpha = (
        1.0
        +
        e_pos
    )

    beta = (
        1.0
        +
        e_neg
    )

    state_score = (
        alpha
        /
        (
            alpha
            +
            beta
        )
    )

    uncertainty = (
        2.0
        /
        (
            alpha
            +
            beta
        )
    )

    return {
        "e_positive":
            float(
                e_pos
            ),

        "e_negative":
            float(
                e_neg
            ),

        "alpha":
            float(
                alpha
            ),

        "beta":
            float(
                beta
            ),

        "state_score":
            float(
                state_score
            ),

        "evidential_uncertainty":
            float(
                uncertainty
            ),
    }
