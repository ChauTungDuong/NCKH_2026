"""Decision logic. Owner: Duong.

Pure functions: no clock, no I/O, no state. Easy to unit-test.

Rules (s_L = liveness score, s_ID = identity cosine score):
  s_L <  tau_L - delta_L                 -> DENIED_SPOOF
  tau_L - delta_L <= s_L < tau_L + delta_L -> REVIEW   (grey zone)
  otherwise (liveness passed):
    s_ID <  tau_ID - delta_ID            -> DENIED_UNKNOWN
    tau_ID - delta_ID <= s_ID < tau_ID + delta_ID -> REVIEW
    s_ID >= tau_ID + delta_ID            -> GRANTED

v0 has no server-side re-check: REVIEW is treated as a denial with ``needs_review=True``.
"""

from dataclasses import dataclass
from typing import NamedTuple

from faceguard.core.interfaces import Decision


@dataclass(frozen=True)
class Thresholds:
    tau_l: float
    delta_l: float
    tau_id: float
    delta_id: float


class Outcome(NamedTuple):
    decision: Decision
    needs_review: bool


def is_spoof(s_l: float, th: Thresholds) -> bool:
    """True when the liveness score is clearly below the grey zone."""
    return s_l < th.tau_l - th.delta_l


def decide(s_l: float, s_id: float | None, th: Thresholds) -> Outcome:
    """Map the two scores to a decision. ``s_id`` may be None only if ``is_spoof(s_l)``."""
    if is_spoof(s_l, th):
        return Outcome(Decision.DENIED_SPOOF, False)
    if s_l < th.tau_l + th.delta_l:
        return Outcome(Decision.REVIEW, True)
    if s_id is None:
        raise ValueError("s_id is required when liveness is not a clear spoof")
    if s_id < th.tau_id - th.delta_id:
        return Outcome(Decision.DENIED_UNKNOWN, False)
    if s_id < th.tau_id + th.delta_id:
        return Outcome(Decision.REVIEW, True)
    return Outcome(Decision.GRANTED, False)
