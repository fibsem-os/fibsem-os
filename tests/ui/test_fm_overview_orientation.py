"""The overview tab, from a stage the FM cannot work at.

An overview acquired at the wrong orientation is not merely unhelpful: the canvas frame
is built from the origin's rotation and tilt, so the tiles would be placed against a
projection that does not describe them. The tab used to let you configure and start one
from anywhere, and the one orientation check it did have -- before a click-to-move --
asked `fm.has_valid_orientation()`, which the `ALLOW_UNKNOWN_ORIENTATIONS` escape hatch
answers yes to unconditionally.

Two different questions are asked, and which one goes where is most of what is tested
here: `available_orientations` (where the objective can image the sample) gates
acquiring and driving the stage; `default_orientation` (the single pose a fluorescence
position is written down as) gates marking. Neither is `valid_orientations`, which is
the looser "FM control is allowed here" and still includes the beam poses.
"""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("qtpy.QtWidgets")

from qtpy.QtWidgets import QDialog, QMessageBox

from fibsem.imaging.overview_session import FLUORESCENCE, OverviewSession
from fibsem.ui.fm.widgets import fm_overview_widget as module
from fibsem.ui.fm.widgets.fm_overview_widget import FMOverviewWidget


@pytest.fixture()
def widget(qapp):
    from tests.fixtures.fm_microscope import build_microscope

    built = FMOverviewWidget(OverviewSession(build_microscope(), FLUORESCENCE))
    # Everything except the pose has to be ready to run, or a test that varies only the
    # orientation is really testing whichever other guard `acquire` reaches first. The
    # objective is the one that bites: `build_microscope` leaves it retracted, and an
    # overview refuses on that before it looks at the stage.
    built.fm.objective.insert()
    return built


# Compustage tilts the whole orientation question: -180° is where the FM looks at the
# sample, 0° is where the electron beam does. Posed directly rather than through
# `move_to_device`, which only knows FIBSEM and FM -- MILLING and NONE have to be
# set here anyway, so all four come from one place.
#
# "NONE" is what `get_stage_orientation` returns for a pose it cannot name at all.
_TILT_DEG = {"FM": -180.0, "SEM": 0.0, "MILLING": -23.0, "NONE": -90.0}


def _pose(widget, orientation: str) -> None:
    """Put the stage at *orientation*, then tell the widget as a real move would."""
    import numpy as np

    from fibsem.structures.settings import FibsemStagePosition

    widget.microscope.stage.move_absolute(
        FibsemStagePosition(
            x=0.0, y=0.0, z=0.0, r=0.0, t=np.deg2rad(_TILT_DEG[orientation])
        )
    )
    assert widget.microscope.stage_movement.stage_orientation() == orientation
    widget._on_stage_moved(widget.microscope.stage.position.get_value())


@pytest.fixture()
def accept_dialog(monkeypatch):
    """Confirm the run, and count how many times the dialog was reached.

    Patched in the refusal tests too: it is modal, so a guard that stopped working would
    hang the suite rather than fail it.
    """
    opened = []

    class _Dialog:
        def __init__(self, **kwargs):
            opened.append(kwargs)

        def exec(self):
            return QDialog.DialogCode.Accepted

    monkeypatch.setattr(module, "FMOverviewConfirmationDialog", _Dialog)
    return opened


@pytest.fixture()
def no_worker(monkeypatch):
    """Stop anything that would start a thread, and record what it was handed."""
    started = []

    class _Worker:
        def __init__(self, func, *args, **kwargs):
            started.append((func, args))

        def start(self, **_):
            return True

        def is_alive(self):
            return True

    monkeypatch.setattr(module, "FunctionWorker", _Worker)
    return started


class TestTheGate:
    def test_the_simulator_starts_posed_for_fluorescence(self, widget):
        """The premise of every other test here, and worth asserting rather than
        assuming: a gate that was open because nothing could close it would look
        exactly like a gate that works."""
        assert widget.microscope.stage_movement.stage_orientation() == "FM"
        assert widget.at_acquisition_orientation() is True

    def test_the_wrong_pose_closes_it(self, widget):
        _pose(widget, "NONE")

        assert widget.at_acquisition_orientation() is False

    def test_acquire_is_disabled_from_the_wrong_pose(self, widget, qapp):
        assert widget.button_acquire.isEnabled() is True

        _pose(widget, "NONE")
        qapp.processEvents()

        assert widget.button_acquire.isEnabled() is False

    def test_acquire_comes_back_on_the_way_home(self, widget, qapp):
        _pose(widget, "NONE")
        qapp.processEvents()
        assert widget.button_acquire.isEnabled() is False, "nothing to come back from"

        _pose(widget, "FM")
        qapp.processEvents()

        assert widget.button_acquire.isEnabled() is True

    def test_display_and_navigation_are_left_alone(self, widget):
        """Looking at an already-acquired overview from the wrong pose is harmless, and
        the settings stay editable so a run can be set up while the stage is moving."""
        _pose(widget, "NONE")

        assert widget.settings_widget.isEnabled() is True
        assert widget.channel_widget.isEnabled() is True

    @pytest.mark.parametrize("orientation", ["SEM", "MILLING", "NONE"])
    def test_every_beam_pose_closes_it(self, widget, qapp, orientation):
        """MILLING especially: it is in `valid_orientations`, so a gate asking that
        question let a full tileset be started from it -- and on every mount we support
        the sample is flipped or translated away from the objective there, so the tiles
        would be of nothing."""
        _pose(widget, orientation)
        qapp.processEvents()

        assert widget.at_acquisition_orientation() is False
        assert widget.button_acquire.isEnabled() is False
        assert widget._may_move() is False

    def test_the_list_is_what_decides_not_a_hard_coded_pose(self, widget, qapp):
        """A system whose objective sees the sample from more than one pose widens the
        device's `available_orientations`; nothing here compares against
        `default_orientation`."""
        widget.microscope.system.stage.devices["FM"].available_orientations = [
            "FM",
            "SEM",
        ]
        _pose(widget, "SEM")
        qapp.processEvents()

        assert widget.at_acquisition_orientation() is True
        assert widget.button_acquire.isEnabled() is True
        assert widget._may_move() is True

    def test_marking_follows_the_device_list_too(self, widget):
        """Marking and acquiring ask the one question now. A marked position becomes a
        lamella's *fluorescence* pose, so it must be a pose the objective actually
        images from -- which is exactly what the device list declares. Widening the
        list widens both: a site whose objective images at SEM may write SEM
        fluorescence poses, which is what the Default Orientation planner already
        allowed."""
        _pose(widget, "SEM")
        assert widget._position_menu(0.0, 0.0) is None, "SEM is not in the list yet"

        widget.microscope.system.stage.devices["FM"].available_orientations = [
            "FM",
            "SEM",
        ]

        assert widget.at_acquisition_orientation() is True
        assert widget._position_menu(0.0, 0.0) is not None


class TestOffsetMounts:
    """The question has an answer on an offset mount now, and the gate uses it.

    The old predicate returned True everywhere off a compustage by documented design
    -- neither axis alone could tell an FM position from a beam one, and refusing on
    an unanswerable question would have left the tab dead on every METEOR. The
    device axis answers it: the gate opens at the FM and closes at the beams.
    """

    @pytest.fixture()
    def offset_widget(self, qapp):
        import fibsem.config as cfg
        from fibsem import utils

        config = os.path.join(cfg.SHIPPED_CONFIG_PATH, "sim-iflm-configuration.yaml")
        microscope, _ = utils.setup_session(config_path=config)
        built = FMOverviewWidget(OverviewSession(microscope, FLUORESCENCE))
        built.fm.objective.insert()
        return built

    def test_the_fluorescence_pose_does_not_report_itself_as_fm(self, offset_widget):
        """The premise: the classifier still cannot name the FM there -- the pose at
        the device is the FIB pose it was carried out in."""
        microscope = offset_widget.microscope
        microscope.stage_movement.move_to_orientation("FIB")
        microscope.stage_movement.move_to_device("FM")

        assert microscope.stage_movement.stage_orientation() == "FIB"

    def test_the_gate_opens_at_the_fm_device(self, offset_widget, qapp):
        microscope = offset_widget.microscope
        microscope.stage_movement.move_to_orientation("FIB")
        microscope.stage_movement.move_to_device("FM")
        offset_widget._on_stage_moved(microscope.stage.position.get_value())
        qapp.processEvents()

        assert offset_widget.at_acquisition_orientation() is True
        assert offset_widget.button_acquire.isEnabled() is True
        assert offset_widget._may_move() is True
        assert offset_widget.orientation_banner.isVisibleTo(offset_widget) is False

    def test_the_gate_closes_at_the_beams(self, offset_widget, qapp):
        """The half that used to be impossible: at the beams in FIB pose the old
        predicate said yes, and an overview started there would have stitched tiles
        of nothing 48.8 mm from the objective."""
        microscope = offset_widget.microscope
        microscope.stage_movement.move_to_orientation("FIB")
        offset_widget._on_stage_moved(microscope.stage.position.get_value())
        qapp.processEvents()

        assert offset_widget.at_acquisition_orientation() is False
        assert offset_widget.button_acquire.isEnabled() is False
        assert offset_widget._may_move() is False
        assert offset_widget.orientation_banner.isVisibleTo(offset_widget) is True


class TestTheRefusal:
    def test_acquire_refuses_from_the_wrong_pose(
        self, widget, accept_dialog, no_worker
    ):
        """The button is not the guard: a host can call this, and the stage can move
        between the click and here."""
        _pose(widget, "NONE")

        widget.acquire()

        assert accept_dialog == [], "asked the user to confirm a run it then refused"

    def test_acquire_runs_once_the_stage_is_posed(
        self, widget, accept_dialog, no_worker
    ):
        _pose(widget, "NONE")
        _pose(widget, "FM")

        widget.acquire()

        assert len(accept_dialog) == 1


class TestTheBanner:
    def test_it_is_hidden_when_the_pose_is_right(self, widget):
        assert widget.orientation_banner.isVisibleTo(widget) is False

    def test_it_names_where_the_stage_is_and_where_it_needs_to_be(self, widget):
        _pose(widget, "SEM")

        assert widget.orientation_banner.isVisibleTo(widget) is True
        assert widget.orientation_notice.text() == (
            "Stage is at the SEM orientation — an overview needs to be at the FM "
            "orientation."
        )

    def test_an_unrecognised_pose_is_not_called_the_none_orientation(self, widget):
        """`get_stage_orientation` returns "NONE" for a pose it cannot name, and "the
        NONE orientation" is not a thing to say to anyone."""
        _pose(widget, "NONE")

        assert widget.orientation_notice.text() == (
            "Stage is at a position that is not a recognised orientation — an overview "
            "needs to be at the FM orientation."
        )

    @pytest.mark.parametrize(
        "allowed,expected",
        [
            (["FM", "SEM"], "the FM or SEM orientation"),
            (["FM", "SEM", "MILLING"], "the FM, SEM or MILLING orientation"),
        ],
    )
    def test_it_names_every_orientation_that_would_do(self, widget, allowed, expected):
        """Not only the one the button goes to: on a system configured for more than one
        the stage may already be a shorter move from a different one."""
        widget.microscope.system.stage.devices["FM"].available_orientations = allowed
        _pose(widget, "NONE")

        assert widget.orientation_notice.text().endswith(f"needs to be at {expected}.")

    def test_it_stays_hidden_at_a_widened_pose(self, widget):
        widget.microscope.system.stage.devices["FM"].available_orientations = [
            "FM",
            "SEM",
        ]
        _pose(widget, "SEM")

        assert widget.orientation_banner.isVisibleTo(widget) is False

    def test_the_button_names_the_device(self, widget):
        """ "Move to FM" means the device, on every mounting.

        It used to follow `default_orientation` -- half of the device/orientation
        mix-up: the button travels, and on an offset mount what it
        does is a traverse, not a re-pose, so an orientation name would be wrong
        exactly where the distinction matters."""
        _pose(widget, "NONE")

        assert widget.button_move_to_fm.text() == "Move to FM"

        widget.fm.default_orientation = "SEM-ish"
        widget._refresh_orientation_banner()

        assert widget.button_move_to_fm.text() == "Move to FM"

    def test_it_goes_away_again(self, widget):
        _pose(widget, "NONE")
        assert widget.orientation_banner.isVisibleTo(widget) is True

        _pose(widget, "FM")

        assert widget.orientation_banner.isVisibleTo(widget) is False


class TestTheMoveAction:
    def test_it_asks_before_moving(self, widget, no_worker, monkeypatch):
        """A real stage move, so it gets the same confirmation as the others here."""
        _pose(widget, "NONE")
        monkeypatch.setattr(
            QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.No
        )

        widget.move_to_fm_device()

        assert no_worker == [], "moved the stage without asking"

    def test_it_moves_when_confirmed(self, widget, no_worker, monkeypatch):
        _pose(widget, "NONE")
        monkeypatch.setattr(
            QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.Yes
        )

        widget.move_to_fm_device()

        assert len(no_worker) == 1
        func, args = no_worker[0]
        assert func == widget._move_to_device_worker
        assert args == ("FM",)

    def test_the_worker_drives_the_stage(self, widget):
        _pose(widget, "NONE")

        widget._move_to_device_worker("FM")

        assert widget.microscope.stage_movement.stage_orientation() == "FM"

    def test_a_failed_move_is_logged_not_raised(self, widget, monkeypatch, caplog):
        """It runs on a worker thread, where an exception has nowhere to go."""

        def _boom(target):
            raise RuntimeError("stage refused")

        monkeypatch.setattr(widget.microscope.stage_movement, "move_to_device", _boom)

        widget._move_to_device_worker("FM")

        assert "stage refused" in caplog.text

    def test_it_refuses_during_a_run(self, widget, no_worker, monkeypatch):
        """The stage is walking the grid; taking it somewhere else mid-tileset is not a
        thing a confirmation dialog should be able to authorise."""
        monkeypatch.setattr(
            QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.Yes
        )
        widget._set_running(True)

        widget.move_to_fm_device()

        assert no_worker == []


class TestTheInfoBarDoesNotPollHardware:
    """A stage poll must not read the objective.

    The canvas info bar shows the objective position, and it used to read it inside
    `_refresh_stage_info` — which runs on every `stage.position.changed`. On a real
    system the FM and the beams share one connection, so each of those reads pointed it
    at the FM, and a beam acquisition mid-workflow found the FM there instead. The
    driver hands the connection back now, but a round-trip per poll for a number that
    only changes when something moves the objective is still the wrong shape.
    """

    @staticmethod
    def _count_objective_reads(widget, monkeypatch) -> list:
        """Replace the objective with one that records every attribute read.

        Through `monkeypatch` so it is put back: the microscope outlives the widget, so
        a spy left in place leaks into whatever runs next.
        """
        reads = []
        real = widget.fm.objective

        class _Spy:
            def __getattr__(self, name):
                reads.append(name)
                return getattr(real, name)

        monkeypatch.setattr(widget.fm, "objective", _Spy())
        return reads

    def test_a_stage_poll_reads_nothing(self, widget, qapp, monkeypatch):
        reads = self._count_objective_reads(widget, monkeypatch)

        widget._on_stage_moved(widget.microscope.stage.position.get_value())
        qapp.processEvents()

        assert reads == [], f"stage poll touched the objective: {reads}"

    def test_the_info_bar_still_says_the_objective(self, widget, qapp):
        """Cached, not dropped — the number is still there, it is just not re-read."""
        widget._refresh_objective_info()
        qapp.processEvents()

        assert "objective" in widget.canvas.canvas._info_text

    def test_a_finished_acquisition_rereads_it(self, widget, qapp, monkeypatch):
        """A z-stack and an autofocus sweep both move the objective, so the cache has to
        be refreshed when one ends — one read, rather than one per poll while it runs."""
        widget.fm.set_acquiring(True, "z-stack")
        qapp.processEvents()
        reads = self._count_objective_reads(widget, monkeypatch)

        widget.fm.set_acquiring(False)
        qapp.processEvents()

        assert "position" in reads, f"did not re-read the objective: {reads}"
