"""Core data contracts used by CES-MEF modules.

Phase 2 keeps the final service contract explicit while allowing evidence metadata
that belongs to later tasks (reliability, OOD, temporal age) to remain unset until
those estimators are fitted in Task 13.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, Optional

import numpy as np

from .constants import BRAIN_STATES, FUSION_ELIGIBLE_STATUSES, MODALITIES


class Modality(str, Enum):
    EEG = "EEG"
    MRI = "MRI"
    RET = "RET"
    FACE = "FACE"
    TEXT = "TEXT"
    QOL = "QOL"
    MOTOR = "MOTOR"


class BrainState(str, Enum):
    STR = "STR"
    ELEC = "ELEC"
    COG = "COG"
    MOT = "MOT"
    AFF = "AFF"
    FUNC = "FUNC"


class ServiceStatus(str, Enum):
    AVAILABLE = "AVAILABLE"
    MISSING = "MISSING"
    FAILED_QC = "FAILED_QC"
    OOD_WARNING = "OOD_WARNING"
    STALE_WARNING = "STALE_WARNING"
    SERVICE_ERROR = "SERVICE_ERROR"


@dataclass
class PatientAssessment:
    patient_id: str
    assessment_id: str
    index_time: datetime
    site: Optional[str] = None
    cohort: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ModalityOutput:
    """Canonical CES-MEF modality-service output.

    State vectors are ordered according to BRAIN_STATES. ``prediction_mask`` is
    essential because not every modality is clinically permitted or trained to
    predict every brain-state dimension. Unsupported entries can therefore remain
    NaN without being mistaken for a negative prediction.
    """

    modality: str
    z: Optional[np.ndarray]
    local_probabilities: Optional[np.ndarray]
    quality: Optional[float]
    reliability: Optional[np.ndarray]
    uncertainty: Optional[np.ndarray]
    ood_score: Optional[float]
    temporal_age: Optional[float]
    explanation: Any
    model_version: str
    provenance: Dict[str, Any]
    status: ServiceStatus
    prediction_mask: Optional[np.ndarray] = None

    @property
    def availability(self) -> int:
        return int(self.status.value in FUSION_ELIGIBLE_STATUSES)

    def validate(self) -> None:
        if self.modality not in MODALITIES:
            raise ValueError(f"Unknown modality: {self.modality}")

        if self.quality is not None and not (0.0 <= float(self.quality) <= 1.0):
            raise ValueError(f"quality must be in [0,1], got {self.quality}")
        if self.ood_score is not None and not (0.0 <= float(self.ood_score) <= 1.0):
            raise ValueError(f"ood_score must be in [0,1], got {self.ood_score}")
        if self.temporal_age is not None and float(self.temporal_age) < 0.0:
            raise ValueError("temporal_age must be >= 0")

        expected = len(BRAIN_STATES)
        mask = None
        if self.prediction_mask is not None:
            mask = np.asarray(self.prediction_mask, dtype=int)
            if mask.shape != (expected,):
                raise ValueError(f"prediction_mask must have shape ({expected},)")
            if not np.all(np.isin(mask, [0, 1])):
                raise ValueError("prediction_mask values must be 0 or 1")

        for name, value in {
            "local_probabilities": self.local_probabilities,
            "reliability": self.reliability,
            "uncertainty": self.uncertainty,
        }.items():
            if value is None:
                continue
            arr = np.asarray(value, dtype=float)
            if arr.shape != (expected,):
                raise ValueError(f"{name} must have shape ({expected},), got {arr.shape}")
            active = np.ones(expected, dtype=bool) if mask is None else mask.astype(bool)
            if np.any(~np.isfinite(arr[active])):
                raise ValueError(f"{name} has non-finite values for active states")
            if np.any(arr[active] < 0.0) or np.any(arr[active] > 1.0):
                raise ValueError(f"{name} active-state values must be in [0,1]")

        if self.availability == 1 and self.z is None:
            raise ValueError("Fusion-eligible modality output must contain z")
