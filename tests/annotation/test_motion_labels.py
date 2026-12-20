import numpy as np

from lerobot.annotation.rebot.motion_labels import compute_motion_labels, motion_phrase


def test_committed_diagonal_motion_detected():
    t = np.linspace(0.0, 2.0, 60)
    # Move +6 cm forward (X), -4 cm right (Y), +5 cm up (Z)
    pos = np.stack([30.0 + 3.0 * t, -2.0 * t, 5.0 + 2.5 * t], axis=1)
    _, _, _, signs = compute_motion_labels(pos)
    assert tuple(signs[10]) == (1, -1, 1)
    assert motion_phrase(signs[10]) == "forward + right + up"


def test_small_oscillatory_adjustments_stay_neutral():
    t = np.arange(120) / 30.0
    # Back-and-forth 0.9 cm peak-to-peak stud wiggles (< min_leg_cm = 1.8 cm)
    pos = np.stack([38.0 + 0.45 * np.sin(2 * np.pi * 1.2 * t), 0.45 * np.cos(2 * np.pi * 1.2 * t), np.full_like(t, 5.0)], axis=1)
    _, _, _, signs = compute_motion_labels(pos)
    assert (signs == 0).all()
    assert motion_phrase(signs[30]) == "neutral"
