"""Every registered event kind is either said in words or listed here as left
to its plain fields, and either wakes the agent or is listed here as silent, so
a new kind is a choice and not a quiet gap."""

from fibsem.ai.agent import wake_lines, watch
from fibsem.workflows.events import kinds, text

# Said by their plain fields (`text._fields`).
PLAIN = frozenset(
    {
        "agent_level_set",
        "agent_second_look_due",
        "agent_session_ended",
        "agent_session_joined",
        "agent_session_started",
        "agent_transcript",
        "coating_deposit_started",
        "coating_sputter_started",
        "coincidence_measured",
        "command_ended",
        "command_started",
        "correlation",
        "experiment_file_added",
        "experiment_file_read",
        "fib_acquisition",
        "fm_acquisition",
        "fm_acquisition_progress",
        "fm_autofocus",
        "follow_on_refused",
        "follow_on_started",
        "grid_loaded",
        "grid_unloaded",
        "grids_changed",
        "microscope_shared",
        "microscope_unshared",
        "milling_progress",
        "milling_reading",
        "objective_state_changed",
        "proposal_suggested",
        "proposal_waiting",
        "queue_changed",
        "sem_acquisition",
        "spot_burn_progress",
        "spot_burn_started",
        "stage_position_changed",
        "suggestion_declined",
        "tiled_acquisition",
        "workflow_start",
        "workflow_stop",
    }
)

# No wake-up line: the agent reads them when it asks, never woken by them.
SILENT = frozenset(
    {
        "agent_called",
        "agent_messages_read",
        "agent_note",
        "agent_refused",
        "agent_sample_set",
        "agent_second_look_due",
        "agent_session_budget",
        "agent_session_ended",
        "agent_session_joined",
        "agent_session_started",
        "agent_stop",
        "agent_transcript",
        "beam_shifted",
        "coating_deposit_started",
        "coating_sputter_started",
        "coincidence_measured",
        "command_started",
        "correlation",
        "edit",
        "evidence",
        "experiment_completed",
        "experiment_file_added",
        "experiment_file_read",
        "fib_acquisition",
        "fm_acquisition",
        "fm_acquisition_progress",
        "fm_autofocus",
        "fm_image_acquired",
        "follow_on_refused",
        "follow_on_started",
        "grid_loaded",
        "grid_unloaded",
        "grids_changed",
        "image_acquired",
        "item_completed",
        "microscope_unshared",
        "milling_progress",
        "objective_state_changed",
        "prompt_answered",
        "prompt_cancelled",
        "prompt_raised",
        "prompt_suggested",
        "prompt_suggestion_dismissed",
        "proposal_asked",
        "proposal_decided",
        "proposal_suggested",
        "proposal_waiting",
        "question_asked",
        "question_released",
        "queue_changed",
        "request_applied",
        "request_raised",
        "review_decided",
        "sem_acquisition",
        "spot_burn_progress",
        "spot_burn_started",
        "stage_moved",
        "stage_position_changed",
        "suggestion_declined",
        "task_step",
        "tiled_acquisition",
        "workflow_changed",
        "workflow_start",
        "workflow_stop",
    }
)


def _instrument_lines():
    return {kind for lines in wake_lines.KINDS.values() for kind in lines}


def test_every_kind_is_described_or_left_plain():
    described = set(text._SAYS)
    assert described <= set(kinds.KINDS), "a describer for an unregistered kind"
    assert set(kinds.KINDS) - described == PLAIN


def test_every_kind_wakes_or_is_silent():
    woken = set(watch.LINES) | _instrument_lines()
    assert woken <= set(kinds.KINDS), "a wake-up line for an unregistered kind"
    assert set(kinds.KINDS) - woken == SILENT


def test_an_instrument_line_never_shadows_the_watcher_s_own():
    assert not set(watch.LINES) & _instrument_lines()
