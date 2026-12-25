import pytest

from calibcascade.schemas import CalibrationRecord


@pytest.fixture
def make():
    """make(n, k, confidence, slice) -> n records, the first k of them wrong."""
    counter = iter(range(10**9))

    def _make(n, k=0, confidence=0.9, slice_tag="en"):
        return [
            CalibrationRecord(
                id=str(next(counter)), slice_tag=slice_tag, confidence=confidence,
                predicted_label="billing", ground_truth="refund" if i < k else "billing",
            )
            for i in range(n)
        ]

    return _make
