"""Data schemas shared by every module."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Ticket(BaseModel):
    """A ticket to classify. ground_truth is only needed for calibration."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="ignore")

    id: str = Field(min_length=1, coerce_numbers_to_str=True)
    text: str = Field(min_length=1)
    slice_tag: str = Field(default="default", min_length=1)
    ground_truth: str | None = None


class CalibrationRecord(BaseModel):
    """One Tier-1 prediction with its human-verified label."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="ignore")

    id: str = Field(min_length=1, coerce_numbers_to_str=True)
    text: str = ""
    slice_tag: str = Field(default="default", min_length=1)
    predicted_label: str = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    ground_truth: str = Field(min_length=1)
    # Set by `predict`: identifies the model, prompt, labels and confidence source.
    tier1_fingerprint: str | None = None

    @property
    def correct(self) -> bool:
        return self.predicted_label == self.ground_truth


class Selection(StrEnum):
    # Splits delta across all candidate taus, so the chosen tau is covered.
    SIMULTANEOUS = "simultaneous"
    # Full delta at every tau. Valid only for a single tau fixed in advance.
    POINTWISE = "pointwise"


class SliceThreshold(BaseModel):
    """Calibrated threshold for one slice (or for all traffic)."""

    tau: float = Field(ge=0.0, le=1.0)
    # False means "escalate everything". Checked before tau, because a model
    # that reports confidence 1.0 would otherwise pass `confidence >= 1.0`.
    feasible: bool
    n_total: int = Field(ge=0)
    n_accepted: int = Field(ge=0)
    k_errors: int = Field(ge=0)
    upper_bound: float | None = Field(default=None, ge=0.0, le=1.0)
    coverage: float = Field(ge=0.0, le=1.0)
    warning: str | None = None

    def accepts(self, confidence: float) -> bool:
        return self.feasible and confidence >= self.tau


class ThresholdPolicy(BaseModel):
    """Everything the router needs. Serialised to policy_thresholds.json."""

    schema_version: int = 1
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    target_error: float = Field(gt=0.0, lt=1.0)
    conf_level: float = Field(gt=0.0, lt=1.0)
    selection: Selection
    candidate_taus: list[float] = Field(min_length=1)
    # Model the calibration data came from. Thresholds do not transfer.
    tier1_model: str | None = None
    tier1_fingerprint: str | None = None
    # Exactly one of these is set.
    global_threshold: SliceThreshold | None = None
    slices: dict[str, SliceThreshold] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _one_mode(self) -> ThresholdPolicy:
        if (self.global_threshold is None) == (not self.slices):
            raise ValueError("set either global_threshold or slices, not both or neither")
        return self

    def lookup(self, slice_tag: str | None) -> SliceThreshold | None:
        """Threshold for a slice, or None if that slice was never calibrated."""
        if self.global_threshold is not None:
            return self.global_threshold
        return self.slices.get(slice_tag) if slice_tag is not None else None
