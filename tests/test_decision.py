import pytest

from faceguard.core.decision import Thresholds, decide
from faceguard.core.interfaces import Decision

# Exactly representable floats, so boundaries are exact:
# liveness grey zone [0.25, 0.75), identity grey zone [0.375, 0.625).
TH = Thresholds(tau_l=0.5, delta_l=0.25, tau_id=0.5, delta_id=0.125)

G, S, U, R = (
    Decision.GRANTED,
    Decision.DENIED_SPOOF,
    Decision.DENIED_UNKNOWN,
    Decision.REVIEW,
)


@pytest.mark.parametrize(
    "s_l, s_id, expected, review",
    [
        # liveness below the grey zone -> spoof (identity ignored)
        (0.0, 0.9, S, False),
        (0.24, 0.9, S, False),
        (0.24, None, S, False),
        # liveness inside the grey zone -> review, even with a perfect identity score
        (0.25, 0.9, R, True),
        (0.5, 0.9, R, True),
        (0.74, 0.9, R, True),
        (0.5, 0.0, R, True),
        # liveness passed, identity below the grey zone -> unknown
        (0.75, 0.0, U, False),
        (0.9, 0.374, U, False),
        # identity inside the grey zone -> review
        (0.9, 0.375, R, True),
        (0.9, 0.5, R, True),
        (0.9, 0.624, R, True),
        # both above -> granted
        (0.75, 0.625, G, False),
        (1.0, 1.0, G, False),
    ],
)
def test_decide(s_l, s_id, expected, review):
    outcome = decide(s_l, s_id, TH)
    assert outcome.decision is expected
    assert outcome.needs_review is review


def test_identity_required_when_liveness_passes():
    with pytest.raises(ValueError):
        decide(0.9, None, TH)
