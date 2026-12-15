"""An alignment step scoring under its floor moves nothing and ends the run,
and a mill whose alignment scored under its floor stops before milling."""

from types import SimpleNamespace

import pytest

from fibsem import alignment
from fibsem.milling.base import FibsemMillingStage
from fibsem.milling.core import AlignmentNotFound, setup_milling
from fibsem.structures.settings import (
    ALIGNMENT_MIN_SCORE,
    BeamType,
    MillingAlignment,
    Point,
)
from tests.fixtures.microscopes import demo_microscope

REF = SimpleNamespace(metadata=SimpleNamespace(beam_type=BeamType.ION))


def _scoring(monkeypatch, scores):
    """Steps that measure a 2 um shift with these scores; the moves made."""
    scores = list(scores)
    moves = []
    monkeypatch.setattr(alignment, "_acquire_from_reference_image", lambda **k: None)
    monkeypatch.setattr(
        alignment,
        "_calculate_shift",
        lambda ref, new, method: alignment.AlignmentIteration(
            shift=Point(2e-6, 0.0), score=scores.pop(0), image=None
        ),
    )
    monkeypatch.setattr(alignment, "_apply_shift", lambda **k: moves.append(k))
    return moves


def test_a_step_under_the_floor_moves_nothing(monkeypatch):
    moves = _scoring(monkeypatch, [0.05])

    result = alignment.beam_shift_alignment_v2(None, REF, min_score=0.1)

    assert moves == []
    assert result.success is False
    assert result.shift == Point(0.0, 0.0)


def test_without_a_floor_a_weak_step_still_moves(monkeypatch):
    moves = _scoring(monkeypatch, [0.05])

    alignment.beam_shift_alignment_v2(None, REF)

    assert len(moves) == 1


def test_a_weak_step_ends_the_run(monkeypatch):
    moves = _scoring(monkeypatch, [0.6, 0.05, 0.6])
    monkeypatch.setattr(alignment, "_record_alignment", lambda *a: None)
    monkeypatch.setattr(alignment.AlignmentResult, "save", lambda *a, **k: "unused")

    run = alignment.multi_step_alignment_v2(
        None,
        REF,
        steps=3,
        acquire_final_image=False,
        validate=False,
        min_score=0.1,
        path="unused",
    )

    assert len(moves) == 1
    assert run.weak_steps == [2]
    assert run.check()["verdict"] == "doubtful"


def test_the_floor_is_on_by_default_and_for_protocols_predating_it():
    assert MillingAlignment().min_score == ALIGNMENT_MIN_SCORE
    assert (
        MillingAlignment.from_dict({"enabled": True}).min_score == ALIGNMENT_MIN_SCORE
    )


microscope = demo_microscope(scope="function")


def _aligned_with(monkeypatch, score):
    """multi_step_alignment_v2 answering one step of *score*; its kwargs."""
    calls = []

    def fake(microscope, ref_image, **kwargs):
        calls.append(kwargs)
        step = alignment.AlignmentIteration(
            shift=Point(0.0, 0.0), score=score, image=None
        )
        step.success = kwargs["min_score"] is None or score >= kwargs["min_score"]
        return alignment.AlignmentResult(
            name="polish",
            reference_image=ref_image,
            subsystem=alignment.AlignmentSubsystem.BEAM_SHIFT,
            method=alignment.DEFAULT_ALIGNMENT_METHOD,
            results=[step],
        )

    monkeypatch.setattr(alignment, "multi_step_alignment_v2", fake)
    return calls


def _stage(tmp_path, min_score):
    stage = FibsemMillingStage(name="polish")
    stage.alignment.min_score = min_score
    stage.output_dir = str(tmp_path)
    return stage


def test_a_mill_whose_alignment_was_not_found_stops(tmp_path, microscope, monkeypatch):
    _aligned_with(monkeypatch, 0.05)

    with pytest.raises(AlignmentNotFound, match="scored 0.05, under the 0.10"):
        setup_milling(microscope, _stage(tmp_path, 0.1))


def test_a_good_match_mills(tmp_path, microscope, monkeypatch):
    calls = _aligned_with(monkeypatch, 0.6)

    setup_milling(microscope, _stage(tmp_path, 0.1))

    assert calls[0]["min_score"] == pytest.approx(0.1)


def test_a_floor_of_zero_is_off(tmp_path, microscope, monkeypatch):
    calls = _aligned_with(monkeypatch, 0.05)

    setup_milling(microscope, _stage(tmp_path, 0.0))

    assert calls[0]["min_score"] is None
