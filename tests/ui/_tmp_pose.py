import math, os, numpy as np, pytest
from qtpy.QtWidgets import QDialog
from tests.fixtures.microscopes import demo_session
from tests.ui.test_aligned_image_import import _destroy_widgets  # noqa
from fibsem.imaging.overview_session import OverviewSession
from fibsem.ui.widgets.overview_widget import FibsemOverviewWidget
from fibsem.ui.widgets.fm_import_dialog import ImportImageDialog
from fibsem.fm.structures import FluorescenceImage
from fibsem.geometry.projection import FMStageProjection
from fibsem.ui.widgets.canvas.aligned_images import image_map
from fibsem.structures.image import FibsemImage
from fibsem.structures.settings import BeamType, FibsemStagePosition, ImageSettings

def beam(scope, r, t, beam_type=BeamType.ELECTRON):
    hfw = 128 * 2e-6
    image = FibsemImage.generate_blank_image(resolution=(128, 128), hfw=hfw)
    state = scope.get_state(beam_type=beam_type)
    state.stage_position = FibsemStagePosition(x=0.0, y=0.0, z=0.0, r=math.radians(r), t=math.radians(t))
    image.metadata.image_settings = ImageSettings(hfw=hfw, beam_type=beam_type)
    image.metadata.microscope_state = state
    image.metadata.system_info = scope.system.info
    image.metadata.hardware_geometry = scope.hardware_geometry()
    return image

@pytest.mark.parametrize("config", ["tfs-hydra-configuration.yaml", "tfs-aquilos2-configuration.yaml", "sim-arctis-configuration.yaml"])
@pytest.mark.parametrize("rt", [(None, None), (151, 40), (151, 0), (0, 40), (151, 52), (331, 40)])
def test_pose(config, rt, tmp_path, monkeypatch):
    monkeypatch.setattr(ImportImageDialog, "exec", lambda d: QDialog.DialogCode.Accepted)
    scope = demo_session(config)
    try:
        sem = scope.stage_movement.orientation("SEM")
        r, t = rt if rt[0] is not None else (math.degrees(sem.r), math.degrees(sem.t))
        w = FibsemOverviewWidget(OverviewSession(scope)); w.resize(900, 700)
        w.set_save_directory(str(tmp_path / "exp"))
        w.set_image(beam(scope, r, t))
        key = w.open_aligned_image(os.environ["CZI"])
        img = FluorescenceImage.load(w.aligned_images.get(key).path)
        frame = w._frame()
        a, _ = image_map(FMStageProjection.from_image(img), img.metadata.stage_position, frame.projection, frame.origin)
        sv = np.linalg.svd(a, compute_uv=False)
        print(f"\nRESULT {config} SEMorient r={math.degrees(sem.r):.0f} t={math.degrees(sem.t):.0f} pretilt={scope.system.stage.shuttle_pre_tilt} | overview r={r} t={t}: ratio={sv[0]/sv[1]:.2f} sv={sv.round(3)}")
        w.close()
    finally:
        scope.disconnect()
