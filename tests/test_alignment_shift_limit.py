"""An alignment told the most it may move refuses a larger shift, moving nothing."""

from types import SimpleNamespace

import pytest

from fibsem import alignment
from fibsem.structures.settings import BeamType, Point


def _patched(monkeypatch, shifts):
    shifts = list(shifts)
    moves = []
    monkeypatch.setattr(alignment, "_acquire_from_reference_image", lambda **k: None)
    monkeypatch.setattr(
        alignment,
        "_calculate_shift",
        lambda ref, new, method: SimpleNamespace(
            shift=Point(*shifts.pop(0)), score=1.0
        ),
    )
    monkeypatch.setattr(alignment, "_apply_shift", lambda **k: moves.append(k))
    return moves


REF = SimpleNamespace(metadata=SimpleNamespace(beam_type=BeamType.ION))


def test_a_shift_over_the_limit_moves_nothing(monkeypatch):
    moves = _patched(monkeypatch, [(8e-6, 6e-6)])  # 10 um
    with pytest.raises(alignment.ShiftOverLimit, match="10.0 um shift"):
        alignment.beam_shift_alignment_v2(None, REF, max_shift_m=5e-6)
    assert moves == []


def test_a_shift_within_the_limit_moves(monkeypatch):
    moves = _patched(monkeypatch, [(3e-6, 0.0)])
    alignment.beam_shift_alignment_v2(None, REF, max_shift_m=5e-6)
    assert len(moves) == 1


def test_the_steps_share_one_limit(monkeypatch):
    moves = _patched(monkeypatch, [(4e-6, 0.0), (4e-6, 0.0)])
    monkeypatch.setattr(alignment, "_record_alignment_that_raised", lambda *a: None)
    with pytest.raises(alignment.ShiftOverLimit):
        alignment.multi_step_alignment_v2(
            None,
            REF,
            steps=2,
            acquire_final_image=False,
            validate=False,
            max_shift_m=6e-6,
        )
    assert len(moves) == 1
