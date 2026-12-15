"""An alignment run for a stand-in ``multi_step_alignment_v2`` to answer."""

from fibsem import alignment


def found(ref_image=None) -> alignment.AlignmentResult:
    """A run with no weak step: the mill it comes before goes on."""
    return alignment.AlignmentResult(
        name="stand-in",
        reference_image=ref_image,
        subsystem=alignment.AlignmentSubsystem.BEAM_SHIFT,
        method=alignment.DEFAULT_ALIGNMENT_METHOD,
        results=[],
    )
