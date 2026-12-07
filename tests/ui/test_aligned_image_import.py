"""An image from other software, imported onto the Overview tab.

Load… takes any image now. One that says where it was taken is placed from its
metadata, as before; any other goes through the import dialog, starts upright at the
centre of the view, and is kept as our own OME-TIFF in the folder its record will
look in. A restore never asks anything.
"""

import os

from tests.fixtures.microscopes import demo_microscope

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
import tifffile

pytest.importorskip("qtpy.QtWidgets")

from qtpy.QtWidgets import QDialog

from fibsem.fm.reader import assumed_geometry, assumed_pose
from fibsem.fm.structures import (
    FluorescenceChannelMetadata,
    FluorescenceImage,
    FluorescenceImageMetadata,
)
from fibsem.geometry.projection import FMStageProjection
from fibsem.imaging.overview_session import OverviewSession
from fibsem.structures.image import FibsemImage
from fibsem.structures.settings import BeamType, FibsemStagePosition, ImageSettings
from fibsem.ui.widgets.canvas.aligned_images import decompose, image_map
from fibsem.ui.widgets.fm_import_dialog import ImportImageDialog
from fibsem.ui.widgets.overview_widget import FibsemOverviewWidget

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")


microscope = demo_microscope("sim-arctis-configuration.yaml")


@pytest.fixture(autouse=True)
def _destroy_widgets(destroy_widgets_after_test):
    """See tests/ui/test_overview_widget.py: the widget leaves top-levels behind."""


@pytest.fixture
def toasts(monkeypatch):
    said = []
    monkeypatch.setattr(
        "fibsem.ui.widgets.overview_widget.notification_service.show_toast",
        lambda text, *a, **k: said.append(text),
    )
    return said


def _beam_image(scope, orientation, beam_type):
    pose = scope.stage_movement.orientation(orientation)
    hfw = 128 * 2e-6
    image = FibsemImage.generate_blank_image(resolution=(128, 128), hfw=hfw)
    state = scope.get_state(beam_type=beam_type)
    state.stage_position = FibsemStagePosition(x=0.0, y=0.0, z=0.0, r=pose.r, t=pose.t)
    image.metadata.image_settings = ImageSettings(hfw=hfw, beam_type=beam_type)
    image.metadata.microscope_state = state
    image.metadata.system_info = scope.system.info
    image.metadata.hardware_geometry = scope.hardware_geometry()
    return image


SQUARE = ("SEM", BeamType.ELECTRON)
FORESHORTENED = ("MILLING", BeamType.ION)


@pytest.fixture
def widget(microscope, tmp_path):
    w = FibsemOverviewWidget(OverviewSession(microscope))
    w.resize(900, 700)
    w.set_save_directory(str(tmp_path / "experiment"))
    w.set_image(_beam_image(microscope, *SQUARE))
    yield w
    w.close()


def _foreign_tiff(folder, name="foreign.tif"):
    """Two channels by three z-slices, as another microscope's ImageJ export."""
    data = np.zeros((3, 2, 32, 40), dtype=np.uint16)  # Z, C, Y, X
    data[:, 0, 4:12, 4:12] = 3000
    data[:, 1, 20:28, 30:38] = 3000
    path = os.path.join(folder, name)
    tifffile.imwrite(
        path,
        data,
        imagej=True,
        resolution=(1 / 0.5, 1 / 0.5),
        metadata={"axes": "ZCYX", "unit": "micron"},
    )
    return path


def _placeable_fm(scope, folder, orientation="FM"):
    """One of our own acquisitions: it says where it was taken."""
    pose = scope.stage_movement.orientation(orientation)
    image = FluorescenceImage(
        data=np.ones((1, 1, 16, 16), dtype=np.uint16),
        metadata=FluorescenceImageMetadata(
            acquisition_datetime="2026-09-23T10:00:00",
            pixel_size_x=1e-6,
            pixel_size_y=1e-6,
            stage_position=FibsemStagePosition(x=0.0, y=0.0, z=0.0, r=pose.r, t=pose.t),
            channels=[
                FluorescenceChannelMetadata(
                    name="GFP",
                    excitation_wavelength=488.0,
                    power=0.5,
                    exposure_time=0.1,
                    gain=1.0,
                    offset=0.0,
                )
            ],
        ),
    )
    image.metadata.geometry = scope.fm_image_geometry()
    path = os.path.join(folder, "ours.ome.tiff")
    image.save(path)
    return path


def _view_centre(widget):
    (x0, x1), (y0, y1) = widget.canvas._ax.get_xlim(), widget.canvas._ax.get_ylim()
    return (x0 + x1) / 2.0, (y0 + y1) / 2.0


@pytest.fixture
def accept(monkeypatch):
    """The dialog, answered with Import after whatever `before` sets on it."""
    from types import SimpleNamespace

    answers = SimpleNamespace(seen=[], before=[])

    def exec(dialog):
        answers.seen.append(dialog)
        for hook in answers.before:
            hook(dialog)
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(ImportImageDialog, "exec", exec)
    return answers


class TestTheStartingPlacement:
    @pytest.mark.parametrize("view", [SQUARE, FORESHORTENED])
    def test_the_centre_lands_on_the_target_upright(self, microscope, view):
        w = FibsemOverviewWidget(OverviewSession(microscope))
        w.resize(900, 700)
        w.set_image(_beam_image(microscope, *view))
        frame = w._frame()
        w.aligned_images.refresh(frame)
        # Preconditions, said: without a scale every canvas point is the origin.
        assert frame is not None and w.canvas.reference_pixel_size
        projection = FMStageProjection(
            geometry=assumed_geometry(microscope), pixel_size=1e-6, shape=(40, 60)
        )
        target = (123.0, -45.0)

        base = w.aligned_images.base_at(projection, assumed_pose(microscope), target)

        a, offset = image_map(projection, base, frame.projection, frame.origin)
        assert w.canvas.metres_to_canvas(*offset) == pytest.approx(target, abs=1e-6)
        assert abs(decompose(a)[1]) == pytest.approx(0.0, abs=1e-6)
        w.close()

    def test_upright_on_an_instrument_whose_sem_view_is_turned(self, microscope):
        """The Arctis runs its SEM at a 180 degree scan rotation. There the assumed
        pose alone shows the image upside down; the opposite rotation is taken."""
        import math

        before = microscope.electron.scan_rotation.value
        microscope.electron.scan_rotation.value = math.pi
        try:
            w = FibsemOverviewWidget(OverviewSession(microscope))
            w.resize(900, 700)
            w.set_image(_beam_image(microscope, *SQUARE))
            frame = w._frame()
            w.aligned_images.refresh(frame)
            projection = FMStageProjection(
                geometry=assumed_geometry(microscope), pixel_size=1e-6, shape=(40, 60)
            )
            pose = assumed_pose(microscope)
            base = w.aligned_images.base_at(projection, pose, (0.0, 0.0))
            a, _ = image_map(projection, base, frame.projection, frame.origin)
            assert abs(decompose(a)[1]) == pytest.approx(0.0, abs=1e-6)
            assert base.r == pytest.approx(pose.r + math.pi)  # the opposite one
            w.close()
        finally:
            microscope.electron.scan_rotation.value = before

    @pytest.mark.parametrize(
        "view, turned",
        [(SQUARE, True), (("FIB", BeamType.ION), False), (FORESHORTENED, True)],
    )
    def test_upright_keeps_its_shape_on_a_pre_tilted_stage(
        self, tmp_path, view, turned
    ):
        """A 40 degree pre-tilt shuttle, in a view that needs the half turn: at the
        same tilt it tips the sample 80 degrees off face-on, stretching a round grid
        nearly 6x in the SEM view. The opposite tilt keeps it as a face-on sample
        looks in that view."""
        import copy
        import math

        from fibsem import config as cfg
        from fibsem import utils
        from tests.fixtures.microscopes import demo_session

        data = utils.load_yaml(
            os.path.join(cfg.SHIPPED_CONFIG_PATH, "tfs-hydra-configuration.yaml")
        )
        data["calibration"]["shuttle_pre_tilt"] = 40.0
        path = str(tmp_path / "pre-tilted.yaml")
        utils.save_yaml(path, data)
        scope = demo_session(path)
        try:
            beam = scope.electron if view[1] is BeamType.ELECTRON else scope.ion
            beam.scan_rotation.value = math.pi if turned else 0.0
            w = FibsemOverviewWidget(OverviewSession(scope))
            w.resize(900, 700)
            w.set_image(_beam_image(scope, *view))
            frame = w._frame()
            w.aligned_images.refresh(frame)
            projection = FMStageProjection(
                geometry=assumed_geometry(scope), pixel_size=1e-6, shape=(40, 60)
            )
            pose = assumed_pose(scope)
            face_on = copy.deepcopy(frame.origin)
            face_on.r, face_on.t = pose.r, pose.t
            expected, _ = image_map(projection, face_on, frame.projection, frame.origin)
            base = w.aligned_images.base_at(projection, pose, (0.0, 0.0))
            a, _ = image_map(projection, base, frame.projection, frame.origin)
            np.testing.assert_allclose(
                np.linalg.svd(a, compute_uv=False),
                np.linalg.svd(expected, compute_uv=False),
                rtol=1e-3,
            )
            assert abs(decompose(a)[1]) == pytest.approx(0.0, abs=1e-6)
            assert base.r % (2 * math.pi) == pytest.approx(
                (pose.r + math.pi) % (2 * math.pi)
            )
            w.close()
        finally:
            scope.disconnect()


class TestLoadAsksOnlyWhenItMustAndKeepsACopy:
    def test_our_own_image_is_placed_without_asking(
        self, widget, microscope, tmp_path, accept
    ):
        path = _placeable_fm(microscope, str(tmp_path))
        key = widget.open_aligned_image(path)
        assert key is not None and accept.seen == []
        assert widget.aligned_images.get(key).path == path

    def test_a_foreign_image_is_asked_about_and_starts_at_the_view_centre(
        self, widget, tmp_path, accept
    ):
        original = _foreign_tiff(str(tmp_path))
        before = open(original, "rb").read()

        key = widget.open_aligned_image(original)

        assert len(accept.seen) == 1
        record = widget.aligned_images.get(key)
        assert record.overlay.centre == pytest.approx(_view_centre(widget), abs=1e-6)
        assert abs(record.overlay.rotation) == pytest.approx(0.0, abs=1e-6)
        assert record.placement == (0.0, 0.0, 0.0, 1.0)
        # The copy is ours, in the folder a record looks in; the original is untouched.
        folder = widget.aligned_image_folder()
        assert os.path.dirname(record.path) == folder
        assert record.path.endswith("foreign.ome.tiff")
        assert open(original, "rb").read() == before
        copy = FluorescenceImage.load(record.path)
        assert copy.data.shape == (2, 3, 32, 40)  # channels first, as confirmed
        assert copy.metadata.pixel_size_x == pytest.approx(0.5e-6)
        assert widget._can_place(copy)

    def test_the_copy_lays_back_where_it_was_imported(self, widget, tmp_path, accept):
        key = widget.open_aligned_image(_foreign_tiff(str(tmp_path)))
        record = widget.aligned_images.get(key)
        centre = record.overlay.centre
        widget.remove_aligned_image(key)

        again = widget.load_aligned_image(record.path)  # as a restore does

        assert len(accept.seen) == 1  # no second question
        placed = widget.aligned_images.get(again).overlay.centre
        assert placed == pytest.approx(centre, abs=1e-6)

    def test_what_the_user_set_in_the_dialog_is_what_is_imported(
        self, widget, tmp_path, accept
    ):
        def answer(dialog):
            dialog.btn_swap.click()  # read the other way: 3 channels by 2 z
            dialog.spin_pixel_size.setValue(0.25)
            dialog.check_flip.setChecked(True)

        accept.before.append(answer)
        key = widget.open_aligned_image(_foreign_tiff(str(tmp_path)))

        copy = FluorescenceImage.load(widget.aligned_images.get(key).path)
        assert copy.data.shape == (3, 2, 32, 40)
        assert copy.metadata.pixel_size_x == pytest.approx(0.25e-6)
        assert "mirrored" in copy.metadata.description

    def test_a_png_is_always_asked_about(self, widget, tmp_path, accept):
        from PIL import Image

        path = str(tmp_path / "screenshot.png")
        Image.fromarray(np.zeros((20, 30, 3), dtype=np.uint8)).save(path)
        key = widget.open_aligned_image(path)
        assert len(accept.seen) == 1
        assert widget.aligned_images.get(key).path.endswith("screenshot.ome.tiff")

    def test_importing_the_same_file_twice_never_overwrites(
        self, widget, tmp_path, accept
    ):
        original = _foreign_tiff(str(tmp_path))
        first = widget.aligned_images.get(widget.open_aligned_image(original)).path
        second = widget.aligned_images.get(widget.open_aligned_image(original)).path
        assert first != second and os.path.isfile(first) and os.path.isfile(second)
        assert second.endswith("foreign-2.ome.tiff")

    def test_cancel_adds_nothing_and_writes_nothing(
        self, widget, tmp_path, monkeypatch
    ):
        monkeypatch.setattr(
            ImportImageDialog, "exec", lambda d: QDialog.DialogCode.Rejected
        )
        assert widget.open_aligned_image(_foreign_tiff(str(tmp_path))) is None
        assert widget.aligned_images.keys() == []
        assert not os.path.exists(widget.aligned_image_folder())

    def test_with_no_view_to_place_it_in_it_says_so_and_does_not_ask(
        self, widget, tmp_path, accept, toasts, monkeypatch
    ):
        monkeypatch.setattr(widget, "_frame", lambda *a, **k: None)
        assert widget.open_aligned_image(_foreign_tiff(str(tmp_path))) is None
        assert accept.seen == []
        assert any("overview first" in text for text in toasts)

    def test_with_nowhere_to_keep_the_copy_it_says_so_and_does_not_ask(
        self, widget, tmp_path, accept, toasts, monkeypatch
    ):
        """No experiment, or no grid on the stage: the copy would have gone to the
        system's temporary folder, where no record could find it again."""
        monkeypatch.setattr(widget, "aligned_image_folder", lambda: None)
        assert widget.open_aligned_image(_foreign_tiff(str(tmp_path))) is None
        assert accept.seen == []
        assert any("experiment" in text for text in toasts)

    def test_our_own_image_needs_no_folder(
        self, widget, microscope, tmp_path, accept, monkeypatch
    ):
        monkeypatch.setattr(widget, "aligned_image_folder", lambda: None)
        path = _placeable_fm(microscope, str(tmp_path))
        assert widget.open_aligned_image(path) is not None

    def test_a_restore_never_asks(self, widget, tmp_path, accept, toasts):
        assert widget.load_aligned_image(_foreign_tiff(str(tmp_path))) is None
        assert accept.seen == []

    def test_the_host_decides_the_folder(self, widget, tmp_path, accept):
        grid_folder = str(tmp_path / "grids" / "grid-1" / "Aligned Images")
        widget.aligned_image_folder = lambda: grid_folder
        key = widget.open_aligned_image(_foreign_tiff(str(tmp_path)))
        assert os.path.dirname(widget.aligned_images.get(key).path) == grid_folder


class TestTheAssumedCamera:
    def test_is_the_systems_fm_camera_when_there_is_one(self, microscope):
        assert assumed_geometry(microscope) == microscope.fm_image_geometry()
        assert assumed_pose(microscope) == microscope.stage_movement.orientation("FM")

    def test_an_offset_fm_images_from_the_pose_its_device_names(self, tmp_path):
        """An offset FM beside the FIB has no FM orientation of its own: it images
        in the FIB pose, and its camera is tilted to match. The SEM pose with that
        camera would stretch an imported image 1.3x on the sample, which no fit
        from points can take out."""
        from fibsem import config as cfg
        from fibsem import utils
        from tests.fixtures.microscopes import demo_session

        data = utils.load_yaml(
            os.path.join(cfg.SHIPPED_CONFIG_PATH, "tfs-hydra-meteor-configuration.yaml")
        )
        for device in data["hardware"]["devices"]:
            if device["name"] == "fm":
                device["driver"] = "demo"
                device.pop("address", None)
                device.pop("port", None)
        path = str(tmp_path / "meteor.yaml")
        utils.save_yaml(path, data)
        scope = demo_session(path)
        try:
            with pytest.raises(ValueError):
                scope.stage_movement.orientation("FM")
            assert assumed_pose(scope) == scope.stage_movement.orientation("FIB")
            assert assumed_geometry(scope) == scope.fm_image_geometry()
        finally:
            scope.disconnect()

    def test_an_fm_position_without_an_fm_fitted_is_not_a_camera(self, tmp_path):
        """An FM position declared with its own pose, the fluorescence microscope
        not fitted: the straight-down camera goes with the SEM pose. Paired with the
        FM pose instead, a round grid landed as a tall ellipse."""
        from fibsem import config as cfg
        from fibsem import utils
        from tests.fixtures.microscopes import demo_session

        data = utils.load_yaml(
            os.path.join(cfg.SHIPPED_CONFIG_PATH, "tfs-hydra-meteor-configuration.yaml")
        )
        for device in data["hardware"]["devices"]:
            if device["name"] == "fm":
                device["driver"] = "demo"
                device.pop("address", None)
                device.pop("port", None)
                device["enabled"] = False
                device["available_orientations"] = ["FM"]
                device["orientation"] = {"r": 0.0, "t": 0.0}
        path = str(tmp_path / "no-fm-fitted.yaml")
        utils.save_yaml(path, data)
        scope = demo_session(path)
        try:
            assert scope.fm is None
            assert scope.stage_movement.orientation("FM") is not None
            assert assumed_pose(scope) == scope.stage_movement.orientation("SEM")
            assert assumed_geometry(scope).camera_tilt == 0.0
        finally:
            scope.disconnect()

    def test_without_an_fm_the_sem_pose_and_a_straight_down_camera(self):
        from tests.fixtures.microscopes import demo_session

        scope = demo_session("tfs-aquilos2-configuration.yaml")
        try:
            assert assumed_pose(scope) == scope.stage_movement.orientation("SEM")
            assert assumed_geometry(scope).camera_tilt == 0.0
        finally:
            scope.disconnect()

    def test_a_czi_lands_face_on_beside_a_tilted_fm_camera(self, tmp_path, monkeypatch):
        """A CZI comes from another microscope, looking straight down at the grid.
        Taken as this system's iFLM camera, 52 degrees off the sample, it stretched
        a round grid into an ellipse about 3x as long as it was wide."""
        from fibsem.ui.widgets.canvas.aligned_images import image_map
        from tests.fixtures.microscopes import demo_session
        from tests.fm.test_reader import _czi_channel, _czi_xml, _czifile

        monkeypatch.setattr(
            ImportImageDialog, "exec", lambda dialog: QDialog.DialogCode.Accepted
        )
        _czifile(
            monkeypatch,
            np.zeros((32, 40), np.uint8),
            "YX",
            _czi_xml(_czi_channel(), pixel_size="1E-06"),
        )
        scope = demo_session("sim-iflm-configuration.yaml")
        try:
            assert scope.fm_image_geometry().camera_tilt != 0.0
            w = FibsemOverviewWidget(OverviewSession(scope))
            w.resize(900, 700)
            w.set_save_directory(str(tmp_path / "experiment"))
            w.set_image(_beam_image(scope, *SQUARE))
            key = w.open_aligned_image(str(tmp_path / "grid.czi"))
            copy = FluorescenceImage.load(w.aligned_images.get(key).path)
            frame = w._frame()
            a, _ = image_map(
                FMStageProjection.from_image(copy),
                copy.metadata.stage_position,
                frame.projection,
                frame.origin,
            )
            assert copy.metadata.geometry.camera_tilt == 0.0
            singular = np.linalg.svd(a, compute_uv=False)
            assert singular[0] == pytest.approx(singular[1], rel=1e-3)
            w.close()
        finally:
            scope.disconnect()


class TestTheHostPointsImportsAtTheGrid:
    def test_the_folder_is_the_grid_under_the_stage(self, tmp_path):
        """So the record that keeps the image needs no second copy; with no grid
        under the stage, no folder, and the widget's own default applies."""
        from types import SimpleNamespace

        from fibsem.applications.autolamella.structures import Experiment
        from fibsem.applications.autolamella.ui.overview.beam import BeamOverviewTab
        from fibsem.workflows.grids import GridRecord

        experiment = Experiment(path=tmp_path, name="import-folder-test")
        grid = GridRecord(name="grid-oak")
        host = SimpleNamespace(
            current_grid=grid,
            experiment=experiment,
            ALIGNED_IMAGES_DIR=BeamOverviewTab.ALIGNED_IMAGES_DIR,
        )
        folder = BeamOverviewTab._aligned_image_folder(host)
        assert folder == os.path.join(str(experiment.grid_path(grid)), "Aligned Images")
        host.current_grid = None
        assert BeamOverviewTab._aligned_image_folder(host) is None


class TestTheMapIsMadeOncePerView:
    """A drag redraws on every mouse move and a stage move rebuilds an equal frame;
    each map made runs three stage transforms. Made once per view, not per redraw."""

    def test_a_drag_and_an_equal_frame_reuse_it_a_new_view_remakes_it(
        self, widget, microscope, tmp_path, monkeypatch
    ):
        import fibsem.ui.widgets.canvas.aligned_images as aligned

        key = widget.load_aligned_image(_placeable_fm(microscope, str(tmp_path)))
        made = []
        real = aligned.image_map
        monkeypatch.setattr(
            aligned, "image_map", lambda *a, **k: made.append(1) or real(*a, **k)
        )
        record = widget.aligned_images.get(key)
        cx, cy = record.overlay.centre
        for step in range(10):
            record.overlay.moved.emit(cx + step, cy)
        widget._refresh_context_overlays()  # an equal frame, rebuilt
        assert made == []

        widget.set_image(_beam_image(microscope, *FORESHORTENED))  # another view
        assert made == [1]
        assert widget.aligned_images.get(key).squash < 1.0  # and it is that view's

    def test_a_removed_image_forgets_its_map(self, widget, microscope, tmp_path):
        key = widget.load_aligned_image(_placeable_fm(microscope, str(tmp_path)))
        widget.remove_aligned_image(key)
        assert key not in widget.aligned_images._maps


class TestTheCopyIsCompressed:
    def test_as_the_files_people_bring_are(self, widget, tmp_path, accept):
        """zlib, which any install reads, with the predictor that makes 16-bit
        stacks compress."""
        key = widget.open_aligned_image(_foreign_tiff(str(tmp_path)))
        with tifffile.TiffFile(widget.aligned_images.get(key).path) as tif:
            assert tif.pages.first.compression.name == "ADOBE_DEFLATE"
            assert tifffile.PREDICTOR(tif.pages.first.predictor).name == "HORIZONTAL"


class TestAnOffsetFmImageIsImportedNotPlacedFromItsPosition:
    """An image taken at an offset FM's station is tens of millimetres from the
    overview's frame: it is imported like one with no position, at the view centre."""

    @pytest.fixture
    def offset(self, tmp_path):
        from fibsem import utils

        config = os.path.join(
            os.path.dirname(__file__),
            "..",
            "..",
            "fibsem",
            "config",
            "sim-iflm-configuration.yaml",
        )
        scope, _ = utils.setup_session(manufacturer="Demo", config_path=config)
        w = FibsemOverviewWidget(OverviewSession(scope))
        w.resize(900, 700)
        w.set_save_directory(str(tmp_path / "experiment"))
        w.set_image(_beam_image(scope, *SQUARE))
        yield scope, w
        w.close()
        scope.disconnect()

    def _taken_at(self, scope, folder, x):
        path = _placeable_fm(scope, folder, orientation="FIB")
        image = FluorescenceImage.load(path)
        pose = scope.stage_movement.orientation("FIB")
        image.metadata.stage_position = FibsemStagePosition(
            x=x, y=0.0, z=0.0, r=pose.r, t=pose.t
        )
        return image

    def test_at_the_fm_station_it_is_asked_about(self, offset, tmp_path, accept):
        scope, widget = offset
        travel = scope.stage_movement.device_origin("FM").x
        image = self._taken_at(scope, str(tmp_path), travel)
        assert not widget._can_place(image)

        path = image.save(os.path.join(str(tmp_path), "at-fm.ome.tiff"))
        key = widget.open_aligned_image(path)

        assert len(accept.seen) == 1
        record = widget.aligned_images.get(key)
        assert record.overlay.centre == pytest.approx(_view_centre(widget), abs=1e-6)

    def test_at_the_beams_it_is_placed_from_its_position(self, offset, tmp_path):
        scope, widget = offset
        assert widget._can_place(self._taken_at(scope, str(tmp_path), 0.0))
