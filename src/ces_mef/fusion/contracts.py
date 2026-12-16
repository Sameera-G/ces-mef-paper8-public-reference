from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ces_mef.schemas import (
    BrainState,
    ModalityOutput,
    ServiceStatus,
)


BRAIN_STATE_ORDER = [
    BrainState.STR.value,
    BrainState.ELEC.value,
    BrainState.COG.value,
    BrainState.MOT.value,
    BrainState.AFF.value,
    BrainState.FUNC.value,
]


@dataclass(frozen=True)
class FusionModalityContract:
    """
    State-aware contract used by CES-MEF Fusion Core v1.

    Arrays are ordered:
    STR, ELEC, COG, MOT, AFF, FUNC.
    """

    modality: str
    z: np.ndarray

    local_probabilities: np.ndarray
    reliability: np.ndarray
    uncertainty: np.ndarray
    prediction_mask: np.ndarray

    quality: float
    ood_score: float

    temporal_age: float | None
    temporal_age_available: bool

    availability: int
    status: str

    explanation: Any
    model_version: Any
    provenance: dict[str, Any]

    def validate(self) -> None:

        z = np.asarray(
            self.z,
            dtype=float,
        )

        if z.ndim != 1:
            raise ValueError(
                "z must be a one-dimensional latent vector"
            )

        if z.size < 1:
            raise ValueError(
                "z must not be empty"
            )

        expected = len(
            BRAIN_STATE_ORDER
        )

        arrays = {
            "local_probabilities":
                self.local_probabilities,
            "reliability":
                self.reliability,
            "uncertainty":
                self.uncertainty,
            "prediction_mask":
                self.prediction_mask,
        }

        for name, value in arrays.items():

            arr = np.asarray(
                value
            )

            if arr.shape != (
                expected,
            ):
                raise ValueError(
                    f"{name} must have shape ({expected},)"
                )

        mask = np.asarray(
            self.prediction_mask,
            dtype=int,
        )

        if not np.all(
            np.isin(
                mask,
                [0, 1],
            )
        ):
            raise ValueError(
                "prediction_mask must contain only 0/1"
            )

        for name in (
            "local_probabilities",
            "reliability",
            "uncertainty",
        ):

            arr = np.asarray(
                getattr(
                    self,
                    name,
                ),
                dtype=float,
            )

            active = mask.astype(
                bool
            )

            if np.any(
                ~np.isfinite(
                    arr[active]
                )
            ):
                raise ValueError(
                    f"{name} contains non-finite active-state values"
                )

            if np.any(
                arr[active] < 0.0
            ) or np.any(
                arr[active] > 1.0
            ):
                raise ValueError(
                    f"{name} active-state values must be in [0,1]"
                )

        for name in (
            "quality",
            "ood_score",
        ):

            value = float(
                getattr(
                    self,
                    name,
                )
            )

            if not (
                0.0
                <= value
                <= 1.0
            ):
                raise ValueError(
                    f"{name} must be in [0,1]"
                )

        if int(
            self.availability
        ) not in (0, 1):
            raise ValueError(
                "availability must be 0 or 1"
            )

        if self.temporal_age_available:

            if self.temporal_age is None:
                raise ValueError(
                    "temporal_age marked available but value is None"
                )

            if float(
                self.temporal_age
            ) < 0.0:
                raise ValueError(
                    "temporal_age must be >= 0"
                )

    def to_modality_output(
        self,
    ) -> ModalityOutput:

        self.validate()

        temporal = (
            float(
                self.temporal_age
            )
            if self.temporal_age_available
            else None
        )

        status_map = {
            "OK":
                ServiceStatus.AVAILABLE,
            "AVAILABLE":
                ServiceStatus.AVAILABLE,
            "OOD_WARNING":
                ServiceStatus.OOD_WARNING,
            "STALE_WARNING":
                ServiceStatus.STALE_WARNING,
            "UNAVAILABLE_QC_FAIL":
                ServiceStatus.FAILED_QC,
            "FAILED_QC":
                ServiceStatus.FAILED_QC,
            "MISSING":
                ServiceStatus.MISSING,
            "SERVICE_ERROR":
                ServiceStatus.SERVICE_ERROR,
        }

        service_status = status_map.get(
            str(
                self.status
            ),
            ServiceStatus.SERVICE_ERROR,
        )

        out = ModalityOutput(
            modality=
                self.modality,

            z=np.asarray(
                self.z,
                dtype=float,
            ),

            local_probabilities=np.asarray(
                self.local_probabilities,
                dtype=float,
            ),

            quality=float(
                self.quality
            ),

            reliability=np.asarray(
                self.reliability,
                dtype=float,
            ),

            uncertainty=np.asarray(
                self.uncertainty,
                dtype=float,
            ),

            ood_score=float(
                self.ood_score
            ),

            temporal_age=
                temporal,

            explanation=
                self.explanation,

            model_version=str(
                self.model_version
            ),

            provenance=dict(
                self.provenance
            ),

            status=
                service_status,

            prediction_mask=np.asarray(
                self.prediction_mask,
                dtype=int,
            ),
        )

        out.validate()

        return out


def eeg_service_v1_to_fusion_contract(
    service_output: dict[str, Any],
) -> FusionModalityContract:
    """
    Adapt frozen EEG Service v1 output into the
    common six-state CES-MEF fusion contract.

    EEG v1 currently supports ELEC only.

    Unsupported states remain NaN and prediction_mask=0.
    """

    if service_output.get(
        "modality"
    ) != "EEG":
        raise ValueError(
            "Expected EEG service output"
        )

    if service_output.get(
        "state_dimension"
    ) != "ELEC":
        raise ValueError(
            "EEG Service v1 must map to ELEC"
        )

    if int(
        service_output.get(
            "latent_dimension",
            -1,
        )
    ) != 64:
        raise ValueError(
            "EEG Service v1 latent dimension must be 64"
        )

    z = np.asarray(
        service_output["z"],
        dtype=float,
    )

    if z.shape != (64,):
        raise ValueError(
            "EEG Service v1 z must have shape (64,)"
        )

    n_states = len(
        BRAIN_STATE_ORDER
    )

    pi = np.full(
        n_states,
        np.nan,
        dtype=float,
    )

    r = np.full(
        n_states,
        np.nan,
        dtype=float,
    )

    u = np.full(
        n_states,
        np.nan,
        dtype=float,
    )

    mask = np.zeros(
        n_states,
        dtype=int,
    )

    elec_index = BRAIN_STATE_ORDER.index(
        "ELEC"
    )

    pi[
        elec_index
    ] = float(
        service_output[
            "local_probability"
        ]
    )

    r[
        elec_index
    ] = float(
        service_output[
            "r"
        ]
    )

    u[
        elec_index
    ] = float(
        service_output[
            "u"
        ]
    )

    mask[
        elec_index
    ] = 1

    delta_status = str(
        service_output.get(
            "delta_t_status",
            "NOT_AVAILABLE",
        )
    )

    delta_value = service_output.get(
        "delta_t"
    )

    temporal_available = (
        delta_status == "AVAILABLE"
        and
        delta_value is not None
    )

    contract = FusionModalityContract(
        modality="EEG",

        z=z,

        local_probabilities=pi,

        reliability=r,

        uncertainty=u,

        prediction_mask=mask,

        quality=float(
            service_output[
                "q"
            ]
        ),

        ood_score=float(
            service_output[
                "o"
            ]
        ),

        temporal_age=(
            float(
                delta_value
            )
            if temporal_available
            else None
        ),

        temporal_age_available=
            temporal_available,

        availability=int(
            service_output[
                "availability"
            ]
        ),

        status=str(
            service_output[
                "status"
            ]
        ),

        explanation=
            service_output.get(
                "explanation"
            ),

        model_version=
            service_output.get(
                "model_version"
            ),

        provenance=dict(
            service_output.get(
                "provenance",
                {},
            )
        ),
    )

    contract.validate()

    return contract
