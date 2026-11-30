"""The quad view's fourth cell: a page selector, and the chamber drawing it opens on."""

import glob
import math
import os

import pytest

from fibsem.structures.system import InsertableDeviceState

pytest.importorskip(
    "qtpy.QtWidgets"
)  # CI installs .[test] only; the UI extra is deliberate

from fibsem import utils
from fibsem.drivers.demo.simulator import STAGE_LIMITS_COMPUSTAGE
from fibsem.geometry.stage_places import is_half_turn
from fibsem.services.sample_handling import bind_sample_handling
from fibsem.structures.settings import FibsemStagePosition
from fibsem.ui.widgets.canvas.quad_view import (
    ItemEditorView,
    MicroscopeViewController,
)


def _microscope(compustage: bool):
    microscope, _ = utils.setup_session(manufacturer="Demo")
    microscope.stage_device.compustage = compustage
    microscope.sample_handling = bind_sample_handling(microscope)
    if compustage:
        microscope.system.stage.shuttle_pre_tilt = 0
        # and the tilt range that reaches a compustage's poses
        stage = microscope.stage_device
        stage._axis_limits = {**stage._axis_limits, "t": STAGE_LIMITS_COMPUSTAGE["t"]}
        stage.position.refresh_metadata()
    return microscope


@pytest.fixture
def microscope():
    return _microscope(compustage=False)


@pytest.fixture
def controller(qapp):
    return MicroscopeViewController()


def _show(controller, microscope, orientation: str):
    microscope.stage_movement.move_to_orientation(orientation)
    position = microscope.stage.position.get_value()
    controller.update_info(microscope, stage_position=position)
    return controller.widget.chamber_view


def test_cell_opens_on_the_chamber_page_with_nothing_drawn(controller):
    cell = controller.widget.page_cell
    assert cell.page == "chamber"
    assert cell.label.text() == "Chamber"
    assert (
        controller.widget.chamber_view._stack.currentWidget()
        is not controller.widget.chamber_view.scene
    )


@pytest.mark.parametrize(
    "orientation, mirrored, milling_angle",
    [("SEM", False, 38.0), ("MILLING", False, 15.0), ("FIB", True, 90.0)],
)
def test_chamber_follows_the_stage_update(
    controller, microscope, orientation, mirrored, milling_angle
):
    chamber = _show(controller, microscope, orientation)
    diagram = chamber.diagram

    assert chamber._stack.currentWidget() is chamber.scene
    assert diagram._orientation == orientation
    assert diagram._mirrored is mirrored
    assert diagram._pre_tilt == microscope.system.stage.shuttle_pre_tilt
    assert diagram.milling_angle() == pytest.approx(milling_angle, abs=0.5)
    assert not diagram._show_readout
    assert "Schematic" in chamber.scene.toolTip()


def test_sem_orientation_is_square_to_the_electron_beam(controller, microscope):
    chamber = _show(controller, microscope, "SEM")
    assert chamber.diagram.surface_tilt() == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize("orientation", ["SEM", "MILLING", "FIB"])
def test_compustage_never_mirrors(controller, qapp, orientation):
    """No rotation axis: the FIB orientation is a tilt, and the beam meets the back."""
    microscope = _microscope(compustage=True)
    chamber = _show(controller, microscope, orientation)
    assert chamber.diagram._mirrored is False
    if orientation == "FIB":
        assert chamber.diagram.milling_angle() == pytest.approx(90.0, abs=0.5)


@pytest.mark.parametrize("orientation, mirrored", [("SEM", False), ("FIB", True)])
def test_mirroring_is_measured_from_the_rotation_reference(
    controller, microscope, orientation, mirrored
):
    """The reference is a system setting, not zero: SEM sits at it, FIB half a turn on."""
    microscope.system.stage.rotation_reference = 120
    microscope.stage_movement.update_orientations()
    chamber = _show(controller, microscope, orientation)
    assert chamber.diagram._mirrored is mirrored


_CONFIGS = sorted(
    glob.glob(
        os.path.join(
            os.path.dirname(__file__),
            "..",
            "..",
            "fibsem",
            "config",
            "*-configuration.yaml",
        )
    )
)


@pytest.mark.parametrize("path", _CONFIGS, ids=os.path.basename)
def test_every_shipped_configuration_draws_its_orientations(qapp, path):
    """Each vendor's numbers -- Tescan's 55 degree column and 180 degree reference, a
    compustage's FIB by tilting -- give the angles the orientations are defined by."""
    microscope, _ = utils.setup_session(config_path=path, manufacturer="Demo")
    controller = MicroscopeViewController()
    angles = {}
    for orientation in ("SEM", "MILLING", "FIB"):
        diagram = _show(controller, microscope, orientation).diagram
        assert diagram.FIB_ANGLE == microscope.system.ion.column_tilt
        angles[orientation] = diagram.milling_angle()
    assert angles["MILLING"] == pytest.approx(
        microscope.system.stage.milling_angle, abs=0.5
    )
    assert angles["FIB"] == pytest.approx(90.0, abs=0.5)


def test_ion_column_drawn_at_the_systems_angle(controller, microscope):
    microscope.system.ion.column_tilt = 55
    chamber = _show(controller, microscope, "SEM")
    assert chamber.diagram.FIB_ANGLE == 55.0
    # Set on this diagram only: the class default is untouched for the others.
    assert type(chamber.diagram).FIB_ANGLE == 0.0


def test_a_position_without_tilt_keeps_the_last_drawing(controller, microscope):
    chamber = _show(controller, microscope, "MILLING")
    before = chamber.diagram.effective_stage_tilt()
    chamber.set_stage(
        FibsemStagePosition(x=0, y=0, z=0, r=0, t=None),
        orientation="NONE",
        pre_tilt=35,
        column_tilt=52,
        rotation_reference=0,
    )
    assert chamber.diagram.effective_stage_tilt() == before


def test_lamella_editor_view_has_no_chamber(qapp, microscope):
    controller = MicroscopeViewController(view=ItemEditorView())
    controller.update_info(
        microscope, stage_position=microscope.stage.position.get_value()
    )


@pytest.mark.parametrize(
    "r_degrees, reference, expected",
    [
        (0, 0, False),
        (180, 0, True),
        (350, 0, False),
        (120, 120, False),
        (300, 120, True),
        (0, 120, True),
        (91, 0, True),
    ],
)
def test_is_half_turn_wraps(r_degrees, reference, expected):
    assert is_half_turn(math.radians(r_degrees), reference) is expected


_ARCTIS = os.path.join(
    os.path.dirname(__file__),
    "..",
    "..",
    "fibsem",
    "config",
    "sim-arctis-configuration.yaml",
)


@pytest.fixture
def arctis():
    microscope, _ = utils.setup_session(config_path=_ARCTIS, manufacturer="Demo")
    assert microscope.fm is not None and microscope._fm_is_a_pose()
    return microscope


def test_an_objective_under_the_stage_is_drawn_from_below(controller, arctis):
    """The Arctis FM looks up at the grid the stage has turned over, so the side view
    has it underneath, retracted until it is inserted."""
    arctis.fm.objective.retract()
    diagram = _show(controller, arctis, "FM").diagram
    assert diagram._show_fm
    assert diagram._objective_inserted is False


def test_the_objective_is_drawn_in_once_it_is_inserted(controller, arctis):
    """Told by whoever moved it, as the FM bar's position is: no read per update."""
    _show(controller, arctis, "FM")
    position = arctis.stage.position.get_value()

    controller.update_info(
        arctis, stage_position=position, objective_state=InsertableDeviceState.INSERTED
    )
    assert controller.widget.chamber_view.diagram._objective_inserted is True

    # A stage update carries no objective state, and keeps the last one.
    controller.update_info(arctis, stage_position=position)
    assert controller.widget.chamber_view.diagram._objective_inserted is True

    controller.update_info(
        arctis, stage_position=position, objective_state=InsertableDeviceState.RETRACTED
    )
    assert controller.widget.chamber_view.diagram._objective_inserted is False


def test_inserting_through_the_objective_widget_reaches_the_drawing(controller, arctis):
    """The path in the app: the objective announces the move, the objective control
    passes its state on, and the chamber redraws."""
    from qtpy.QtWidgets import QWidget

    from fibsem.ui.fm.widgets.objective_control_widget import ObjectiveControlWidget

    class _Host(QWidget):
        microscope = arctis

        def _view_controller(self):
            return controller

    arctis.fm.objective.retract()
    _show(controller, arctis, "FM")
    host = _Host()
    widget = ObjectiveControlWidget(arctis.fm, parent=host)
    try:
        arctis.fm.objective.insert()
        assert controller.widget.chamber_view.diagram._objective_inserted is True
        arctis.fm.objective.retract()
        assert controller.widget.chamber_view.diagram._objective_inserted is False
    finally:
        widget.close()


def test_a_system_without_that_objective_draws_none(controller, microscope):
    diagram = _show(controller, microscope, "SEM").diagram
    assert not diagram._show_fm
