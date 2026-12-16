from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ces_mef.fusion import (
    BRAIN_STATE_ORDER,
    FusionModalityContract,
    FusionParameters,
    compute_state_fusion,
    eeg_service_v1_to_fusion_contract,
    evidential_output_from_raw_evidence,
    normalized_jsd_binary,
)


def synthetic_contract(
    modality: str,
    *,
    probability: float,
    quality: float = 1.0,
    reliability: float = 1.0,
    uncertainty: float = 0.0,
    ood_score: float = 0.0,
    availability: int = 1,
) -> FusionModalityContract:

    n_states = len(
        BRAIN_STATE_ORDER
    )

    pi = np.full(
        n_states,
        np.nan,
    )

    r = np.full(
        n_states,
        np.nan,
    )

    u = np.full(
        n_states,
        np.nan,
    )

    mask = np.zeros(
        n_states,
        dtype=int,
    )

    idx = BRAIN_STATE_ORDER.index(
        "ELEC"
    )

    pi[idx] = probability
    r[idx] = reliability
    u[idx] = uncertainty
    mask[idx] = 1

    contract = FusionModalityContract(
        modality=modality,
        z=np.ones(
            4,
            dtype=float,
        ),
        local_probabilities=pi,
        reliability=r,
        uncertainty=u,
        prediction_mask=mask,
        quality=quality,
        ood_score=ood_score,
        temporal_age=None,
        temporal_age_available=False,
        availability=availability,
        status=(
            "OK"
            if availability
            else "MISSING"
        ),
        explanation={},
        model_version="synthetic_test",
        provenance={},
    )

    contract.validate()

    return contract


def test_jsd_identical_is_zero():

    value = normalized_jsd_binary(
        0.7,
        0.7,
    )

    assert abs(
        value
    ) < 1e-12


def test_jsd_opposites_near_one():

    value = normalized_jsd_binary(
        0.0,
        1.0,
    )

    assert value > 0.999


def test_single_modality_conflict_not_estimable():

    contract = synthetic_contract(
        "EEG",
        probability=0.7,
    )

    params = FusionParameters(
        eta=np.zeros(
            (
                1,
                6,
            )
        ),
        clinical_admissibility=np.ones(
            (
                1,
                6,
            )
        ),
        temporal_lambda=np.zeros(
            (
                1,
                6,
            )
        ),
    )

    result = compute_state_fusion(
        [contract],
        params,
        "ELEC",
    )

    assert result.conflict_value == 0.0

    assert (
        result.conflict_status
        ==
        "NOT_ESTIMABLE"
    )

    assert (
        result.active_modalities
        ==
        ("EEG",)
    )


def test_conflict_reduces_ses():

    a = synthetic_contract(
        "EEG",
        probability=0.99,
    )

    b = synthetic_contract(
        "MRI",
        probability=0.01,
    )

    params = FusionParameters(
        eta=np.zeros(
            (
                2,
                6,
            )
        ),
        clinical_admissibility=np.ones(
            (
                2,
                6,
            )
        ),
        temporal_lambda=np.zeros(
            (
                2,
                6,
            )
        ),
        conflict_delta=1.0,
    )

    result = compute_state_fusion(
        [
            a,
            b,
        ],
        params,
        "ELEC",
    )

    assert (
        result.conflict_status
        ==
        "ESTIMATED"
    )

    assert result.conflict_value > 0.8

    assert (
        result.evidence_sufficiency
        <
        result.evidence_coverage
    )


def test_quality_reduces_coverage():

    high = synthetic_contract(
        "EEG",
        probability=0.7,
        quality=1.0,
    )

    low = synthetic_contract(
        "EEG",
        probability=0.7,
        quality=0.2,
    )

    params = FusionParameters(
        eta=np.zeros(
            (
                1,
                6,
            )
        ),
        clinical_admissibility=np.ones(
            (
                1,
                6,
            )
        ),
        temporal_lambda=np.zeros(
            (
                1,
                6,
            )
        ),
    )

    high_result = compute_state_fusion(
        [high],
        params,
        "ELEC",
    )

    low_result = compute_state_fusion(
        [low],
        params,
        "ELEC",
    )

    assert (
        low_result.evidence_coverage
        <
        high_result.evidence_coverage
    )


def test_evidential_zero_ses_returns_vacuous_state():

    out = evidential_output_from_raw_evidence(
        10.0,
        2.0,
        0.0,
    )

    assert out["alpha"] == 1.0
    assert out["beta"] == 1.0
    assert out["state_score"] == 0.5
    assert out["evidential_uncertainty"] == 1.0


def test_eeg_service_adapter():

    path = Path(
        "outputs/"
        "eeg_service_v1_validation/"
        "sub-0092_service_contract.json"
    )

    service = json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )

    contract = (
        eeg_service_v1_to_fusion_contract(
            service
        )
    )

    idx = BRAIN_STATE_ORDER.index(
        "ELEC"
    )

    assert contract.modality == "EEG"
    assert contract.z.shape == (64,)
    assert contract.prediction_mask.sum() == 1
    assert contract.prediction_mask[idx] == 1

    assert abs(
        contract.local_probabilities[
            idx
        ]
        -
        service[
            "local_probability"
        ]
    ) < 1e-12

    canonical = (
        contract.to_modality_output()
    )

    assert canonical.availability == 1


def test_admissibility_zero_blocks_modality():

    contract = synthetic_contract(
        "EEG",
        probability=0.8,
    )

    c = np.ones(
        (
            1,
            6,
        )
    )

    idx = BRAIN_STATE_ORDER.index(
        "ELEC"
    )

    c[
        0,
        idx,
    ] = 0.0

    params = FusionParameters(
        eta=np.zeros(
            (
                1,
                6,
            )
        ),
        clinical_admissibility=c,
        temporal_lambda=np.zeros(
            (
                1,
                6,
            )
        ),
    )

    result = compute_state_fusion(
        [contract],
        params,
        "ELEC",
    )

    assert result.active_modalities == ()
    assert result.evidence_coverage == 0.0
    assert result.evidence_sufficiency == 0.0
    assert result.conflict_status == "NOT_ESTIMABLE"
