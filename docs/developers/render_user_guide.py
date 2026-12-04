# ruff: noqa: E402  (the repo import comes before the fibsem imports on purpose)
"""Render the user guide's screenshots from the running application.

Every image in the user guide on fibsemos.org is produced here, from the real
AutoLamella window driven against the Demo microscope with the sample scene on,
so the guide can be re-shot after any UI change instead of rotting. Widget
callouts (the red boxes) are drawn from the widgets' own geometry, so a renamed
or removed widget fails the run rather than leaving a stale box.

Run from the repo root, with the docs site checked out beside this repository
(or pass --site):

    python docs/developers/render_user_guide.py                 # every page
    python docs/developers/render_user_guide.py getting-started # one page
    python docs/developers/render_user_guide.py --list

Renders on Qt's offscreen platform by default, so it needs no display and the
output does not depend on the screen it ran on; set QT_QPA_PLATFORM to override.

User state is redirected to a temporary directory for the run, so the machine's
own configuration registry and preferences are neither read nor written, and
nothing in a screenshot names the machine or the person who ran it.
"""

import argparse
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

# render the code this file lives with, not an installed copy elsewhere
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

# before Qt is imported: the platform is read when the QApplication is built
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from qtpy.QtCore import QEventLoop, QPoint, QRect, Qt, QTimer
from qtpy.QtGui import QColor, QFont, QPainter, QPen, QPixmap
from qtpy.QtWidgets import QApplication, QDialog, QWidget

import fibsem.config as cfg
from fibsem import guided_setup
from fibsem.guided_setup import LOCATION_MICROSCOPE, LOCATION_SUPPORT
from fibsem.ui.qt.style import set_app_style


def _find_site() -> Path:
    """The docs site checkout: a sibling of this repo, or of a parent of it
    (a git worktree under .claude/worktrees is two levels down)."""
    for parent in (ROOT, *ROOT.parents):
        candidate = parent / "fibsem-os.github.io"
        if (candidate / "package.json").exists():
            return candidate
    return ROOT.parent / "fibsem-os.github.io"


DEFAULT_SITE = _find_site()
IMG_SUBDIR = Path("public") / "doc" / "img"
# A typical microscope-computer window; there is no screen to clamp it. The control
# panel's tab bar clips at this size, as it does for real users.
WINDOW_SIZE = (1600, 1000)

# The shipped development configurations, registered in memory for the run
# under the names the guide uses. Neither touches the machine's registry.
SIM_CONFIGURATIONS = {
    "sim-arctis": "sim-arctis-configuration.yaml",
    "sim-iflm": "sim-iflm-configuration.yaml",
}

# The worked example's folders on a Windows support PC. Nothing in a screenshot
# may show the path of the machine the harness ran on.
EXAMPLE_CONFIG_DIR = r"C:\fibsemOS\config"
EXAMPLE_EXPERIMENT_DIR = r"D:\fibsemOS\experiments"
# The worked example's experiment: what the AutoLamella pages run against
EXAMPLE_EXPERIMENT_NAME = "yeast-grid-a"
EXAMPLE_EXPERIMENT_METADATA = {
    "description": "Yeast on grid A, first session",
    "user": "Operator",
    "project": "CLEM pilot",
    "organisation": "Example Institute",
}

CALLOUT_COLOUR = QColor(230, 57, 70)  # the guide's red: the badges
CALLOUT_LINE = QColor(230, 57, 70, 170)  # the boxes, lighter so they do not shout
CALLOUT_WIDTH = 2
CALLOUT_PAD = 4


class Box:
    """A callout drawn as a region: a light box round the widget plus its badge.

    A bare widget in a callout list gets the badge alone. Regions (a panel, a
    tab bar) want the box, because it says "this area"; a single control does
    not, because the box only repeats the control's own edge.
    """

    def __init__(self, widget: QWidget):
        self.widget = widget


Callout = Union[QWidget, Box]
Widgets = Union[Callout, Sequence[Callout]]

# page name -> render function, in the order the guide lists them
PAGES: Dict[str, Callable[["Harness"], None]] = {}


def page(name: str):
    """Register a page renderer. One function per guide page, in nav order."""

    def register(fn):
        PAGES[name] = fn
        return fn

    return register


class Harness:
    """One application, one window, driven to named states and photographed."""

    def __init__(self, site: Path, scale: int = 1):
        self.site = site
        self.img_root = site / IMG_SUBDIR
        self.scale = scale
        self.manifest: Dict[str, List[str]] = {}
        self._page: Optional[str] = None
        self._tmp = tempfile.TemporaryDirectory(prefix="fibsem-user-guide-")
        self._redirect_user_state(Path(self._tmp.name))
        # acquisitions made with no experiment open (the FM's, for one) save
        # into the working directory; keep them out of the checkout
        self._cwd = os.getcwd()
        os.chdir(self._tmp.name)

        self.app = QApplication.instance() or QApplication(sys.argv)
        set_app_style(self.app)
        from fibsem.ui.qt.gc import install_main_thread_gc

        self._gc = install_main_thread_gc(parent=self.app)

        from fibsem.applications.autolamella.ui.window import AutoLamellaWindow

        self.window = AutoLamellaWindow()
        self.window.resize(*WINDOW_SIZE)
        self.window.show()
        self.pump(500)

    # -- state isolation ----------------------------------------------------

    @staticmethod
    def _redirect_user_state(tmp: Path) -> None:
        """Point every user-state file at a scratch directory for this run.

        These are module globals read at call time, so rebinding them here is
        enough: is_first_run() sees no registry file (a fresh install), the
        wizard's save lands in the scratch directory, and preferences written
        during the run never reach the machine's own file.
        """
        cfg.USER_CONFIGURATIONS_PATH = str(tmp / "user-configurations.yaml")
        cfg.USER_PREFERENCES_PATH = str(tmp / "user-preferences.yaml")
        cfg.POSITION_PATH = str(tmp / "saved-positions.yaml")
        cfg.LEGACY_POSITIONS_PATH = str(tmp / "positions.yaml")
        # Session state -- saved positions, grids in the holder, FM working state --
        # is written as the operator works, so it goes to the scratch directory too.
        import fibsem.session_state as session_state

        session_state.SESSION_STATE_DIRECTORY = str(tmp / "session")
        # the stage module imports the holder paths by name, so rebinding
        # cfg's is not enough: a calibration would land in the real file
        from fibsem.services import sample_handling as stage_module

        holder_path = str(tmp / "sample-holder.yaml")
        occupancy_path = str(tmp / "sample-holder-occupancy.yaml")
        cfg.SAMPLE_HOLDER_CONFIGURATION_PATH = holder_path
        cfg.SAMPLE_HOLDER_OCCUPANCY_PATH = occupancy_path
        stage_module.SAMPLE_HOLDER_CONFIGURATION_PATH = holder_path
        # Copies, not the shipped files: the calibration wizard saves the holder
        # into the configuration it was connected with.
        for name, filename in SIM_CONFIGURATIONS.items():
            copy = tmp / filename
            shutil.copyfile(os.path.join(cfg.SHIPPED_CONFIG_PATH, filename), copy)
            cfg.USER_CONFIGURATIONS[name] = {"path": str(copy)}

    # -- driving ------------------------------------------------------------

    def pump(self, ms: int = 100) -> None:
        """Run the event loop for a while: paints, timers, queued signals."""
        loop = QEventLoop()
        QTimer.singleShot(ms, loop.quit)
        loop.exec()

    @property
    def ui(self):
        return self.window

    @property
    def connection(self):
        return self.ui.system_widget

    def select_configuration(self, name: str) -> None:
        combo = self.connection.comboBox_configuration
        if combo.findText(name) == -1:
            combo.addItem(name)
        combo.setCurrentText(name)
        self.pump()

    def connect(self, name: str = "sim-arctis") -> None:
        """Connect to a simulator configuration the way the Connection tab does.

        Idempotent: a page that finds the previous page's connection still up
        keeps it if it is the right one. The Connection button toggles, so
        pressing it while connected would disconnect.
        """
        if self.connection.microscope is not None:
            if self.connection.comboBox_configuration.currentText() == name:
                return
            self.disconnect()
        self.select_configuration(name)
        self.connection.connect_to_microscope()
        # the connect builds the microscope tabs; let them lay out and paint,
        # and let the connect toast expire before anything is photographed
        self.pump(4000)
        if self.connection.microscope is None:
            raise RuntimeError(f"connect to {name} failed")

    def disconnect(self) -> None:
        if self.connection.microscope is not None:
            self.connection.connect_to_microscope()  # toggles
            self.pump(500)

    def first_run(self, on: bool) -> None:
        """Show or hide the first-run offer on the Connection tab."""
        guided_setup.is_first_run = lambda: on
        self.connection.refresh_first_run_offer()
        self.pump()

    def wait_acquisition(self, widget, timeout_ms: int = 30000) -> None:
        """Pump until the image widget's acquisition worker has finished."""
        waited = 0
        while getattr(widget, "is_acquiring", False) and waited < timeout_ms:
            self.pump(100)
            waited += 100
        if getattr(widget, "is_acquiring", False):
            raise RuntimeError("acquisition did not finish")
        self.pump(300)

    def wait_move(self, control, image_widget, timeout_ms: int = 60000) -> None:
        """Pump until a stage move and the images it retakes have finished."""
        waited = 0
        while waited < timeout_ms:
            self.pump(200)
            waited += 200
            if control.pushButton_move.isEnabled() and not getattr(
                image_widget, "is_acquiring", False
            ):
                break
        else:
            raise RuntimeError("stage move did not finish")
        self.pump(500)

    @staticmethod
    def image_point_rect(
        canvas, panel: QWidget, x: int, y: int, radius: int = 16
    ) -> QRect:
        """A box around image pixel (x, y) of ``canvas``, in ``panel`` coordinates.

        matplotlib's display coordinates are physical pixels with y upwards;
        Qt's are logical with y downwards.
        """
        ratio = canvas.devicePixelRatioF()
        dx, dy = canvas._ax.transData.transform((x, y))
        qx, qy = dx / ratio, canvas.height() - dy / ratio
        origin = canvas.mapTo(panel, QPoint(int(qx), int(qy)))
        return QRect(origin.x() - radius, origin.y() - radius, 2 * radius, 2 * radius)

    def wait_fm(self, fm_control, timeout_ms: int = 300000) -> None:
        """Pump until the fluorescence widget's acquisition has finished."""
        waited = 0
        self.pump(500)
        while (
            fm_control.is_acquisition_active or fm_control._has_worker
        ) and waited < timeout_ms:
            self.pump(200)
            waited += 200
        if fm_control.is_acquisition_active or fm_control._has_worker:
            raise RuntimeError("fluorescence acquisition did not finish")
        self.pump(800)

    def ensure_experiment(self):
        """Open the worked example's experiment, creating it on the first call.

        Created the way the Create Experiment dialog does it, in the scratch
        directory, with the shipped task protocol copied in; then adopted by
        the app, which is what enables the AutoLamella tabs.
        """
        if self.ui.experiment is not None:
            return self.ui.experiment
        from fibsem.applications.autolamella import config as al_cfg
        from fibsem.applications.autolamella.structures import (
            AutoLamellaTaskProtocol,
            Experiment,
        )

        path = os.path.join(self._tmp.name, EXAMPLE_EXPERIMENT_NAME)
        experiment = Experiment.create(
            path=path,
            name=EXAMPLE_EXPERIMENT_NAME,
            metadata=dict(EXAMPLE_EXPERIMENT_METADATA),
        )
        experiment.task_protocol = AutoLamellaTaskProtocol.load(
            al_cfg.TASK_PROTOCOL_PATH
        )
        experiment.task_protocol.save(os.path.join(experiment.path, "protocol.yaml"))
        self.ui.session.adopt(experiment)
        self.pump(1500)
        return experiment

    def show_main_tab(self, title: str) -> None:
        """Select a main-window tab by its label (Microscope, Overview, ...)."""
        tabs = self.window.tab_widget
        for i in range(tabs.count()):
            if tabs.tabText(i).strip() == title:
                tabs.setCurrentIndex(i)
                self.pump(300)
                return
        raise RuntimeError(f"no main tab named {title!r}")

    def cell_positions(self, count: int = 3, reach: float = 300e-6):
        """Stage positions of ``count`` cells on film near the scene's anchor.

        Read from the simulator's own feature list and checked against its
        support masks, so a marked position is on a cell and never on a grid
        bar, a hole or a rip: what a user would pick on an overview.
        """
        import numpy as np

        from fibsem.geometry.projection import BeamStageProjection
        from fibsem.structures.settings import BeamType

        microscope = self.connection.microscope
        scene = microscope._connection.sample_scene
        projection = BeamStageProjection.from_microscope(
            microscope, beam_type=BeamType.ELECTRON
        )
        reference = scene.reference_position
        chosen = []
        cells = [f for f in scene.features if f.kind == "cell"]
        for cell in sorted(cells, key=lambda f: -f.sigma):
            if abs(cell.x) > reach or abs(cell.y) > reach * 0.7:
                continue
            # the cell and a ring 20 um round it must be on film: off the bars,
            # rips and rim (a holey film's holes are under every cell)
            ring = 20e-6
            xs = np.array([cell.x, cell.x - ring, cell.x + ring, cell.x, cell.x])
            ys = np.array([cell.y, cell.y, cell.y, cell.y - ring, cell.y + ring])
            bars, holes, rips, rim, beyond = scene.film_masks(xs, ys)
            if bars.any() or rips.any() or rim.any() or beyond.any():
                continue
            if any(
                (cell.x - c.x) ** 2 + (cell.y - c.y) ** 2 < (80e-6) ** 2 for c in chosen
            ):
                continue
            chosen.append(cell)
            if len(chosen) == count:
                break
        if len(chosen) < count:
            raise RuntimeError(f"only {len(chosen)} cells on film within reach")
        return [projection.from_plane(c.x, c.y, reference) for c in chosen]

    def ensure_lamellae(self, count: int = 3):
        """The worked example's lamellae, one on each of ``count`` cells."""
        experiment = self.ensure_experiment()
        if len(experiment.positions) >= count:
            return list(experiment.positions)
        for position in self.cell_positions(count)[len(experiment.positions) :]:
            self.ui.panel.experiment_tab.add_new_lamella(stage_position=position)
            self.pump(400)
        self.pump(500)
        return list(experiment.positions)

    def show_tab(self, index: int) -> None:
        self.window.tab_widget.setCurrentIndex(index)
        self.pump()

    # -- photographing ------------------------------------------------------

    def begin_page(self, name: str) -> None:
        self._page = name
        self.manifest[name] = []
        (self.img_root / name).mkdir(parents=True, exist_ok=True)

    def shot(
        self,
        name: str,
        target: Optional[QWidget] = None,
        callouts: Optional[Widgets] = None,
        numbered: bool = False,
        crop: bool = False,
        callout_rects: Optional[Sequence[QRect]] = None,
        clicks: Optional[Sequence[Tuple[QRect, str]]] = None,
        height: Optional[int] = None,
    ) -> Path:
        """Grab ``target`` (the window by default) and write ``<page>/<name>.png``.

        ``callouts`` are widgets to mark, in ``target``'s coordinate space: a
        bare widget gets a numbered badge, a ``Box(widget)`` a light box as
        well. With ``numbered`` each carries its 1-based index for the prose
        to refer to. A callout that is not visible raises: the guide must not
        describe a control the reader cannot see. ``crop`` trims a panel to
        the area its visible children occupy, so a tall tab with three rows
        of controls is not mostly empty.
        """
        assert self._page, "call begin_page first"
        target = target or self.window
        self.pump(150)
        region = QRect(QPoint(0, 0), target.size())
        pad = QPoint(0, 0)
        if crop:
            # room for a badge outside the outermost box; a target with no
            # such room of its own is padded with its background instead
            margin = CALLOUT_PAD + 14
            wanted = self._occupied(target).adjusted(-margin, -margin, margin, margin)
            if height is not None:
                # a list that stretches to fill its tab is mostly empty rows
                wanted.setHeight(min(wanted.height(), height))
            region = wanted & region
            pad = region.topLeft() - wanted.topLeft()
            region_size = wanted.size()
        pixmap = target.grab(region)
        if crop and (pad.x() or pad.y() or region.size() != region_size):
            ratio = pixmap.devicePixelRatio()
            padded = QPixmap(
                int(region_size.width() * ratio), int(region_size.height() * ratio)
            )
            padded.setDevicePixelRatio(ratio)
            padded.fill(QColor(pixmap.toImage().pixel(0, 0)))
            painter = QPainter(padded)
            painter.drawPixmap(pad, pixmap)
            painter.end()
            pixmap = padded
            region = wanted
        shift = -region.topLeft()
        marks: List[Tuple[QRect, bool]] = []
        if callouts:
            marks += self._callout_rects(target, callouts)
        if callout_rects:
            marks += [(r, True) for r in callout_rects]
        if marks:
            self._draw_callouts(
                pixmap, [(r.translated(shift), boxed) for r, boxed in marks], numbered
            )
        if clicks:
            self._draw_clicks(pixmap, [(r.translated(shift), t) for r, t in clicks])
        if self.scale == 1 and pixmap.devicePixelRatio() != 1:
            # a retina grab is 2x; the guide serves 1x
            image = pixmap.toImage().scaled(
                region.width(),
                region.height(),
                Qt.AspectRatioMode.IgnoreAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            image.setDevicePixelRatio(1)
            pixmap = QPixmap.fromImage(image)
        path = self.img_root / self._page / f"{name}.png"
        if not pixmap.save(str(path)):
            raise RuntimeError(f"could not write {path}")
        self.manifest[self._page].append(path.name)
        print(f"  {self._page}/{path.name}  {pixmap.width()}x{pixmap.height()}")
        return path

    @staticmethod
    def _occupied(target: QWidget) -> QRect:
        """The bounding box of the target's visible descendants, in its coordinates."""
        rect = QRect()
        for child in target.findChildren(QWidget):
            if child.isVisible() and child.width() > 0 and child.height() > 0:
                origin = child.mapTo(target, QPoint(0, 0))
                rect = rect.united(QRect(origin, child.size()))
        return rect if rect.isValid() else QRect(QPoint(0, 0), target.size())

    @staticmethod
    def _callout_rects(target: QWidget, callouts: Widgets) -> List[Tuple[QRect, bool]]:
        """Each callout's rectangle in ``target``'s coordinates, and whether
        it is boxed.

        A callout that is not visible raises: the guide must not describe a
        control the reader cannot see.
        """
        if isinstance(callouts, (QWidget, Box)):
            callouts = [callouts]
        marks = []
        for i, callout in enumerate(callouts, start=1):
            boxed = isinstance(callout, Box)
            widget = callout.widget if boxed else callout
            if not widget.isVisible():
                raise RuntimeError(
                    f"callout {i} ({type(widget).__name__}) is not visible"
                )
            marks.append(
                (QRect(widget.mapTo(target, QPoint(0, 0)), widget.size()), boxed)
            )
        return marks

    @staticmethod
    def _draw_callouts(
        pixmap: QPixmap, marks: Sequence[Tuple[QRect, bool]], numbered: bool
    ) -> None:
        """Badge each mark at its top-left corner, and box the ones flagged."""
        # QPainter paints a high-DPI pixmap in logical coordinates already
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        pen = QPen(CALLOUT_LINE, CALLOUT_WIDTH)
        painter.setPen(pen)
        font = QFont()
        font.setBold(True)
        font.setPixelSize(16)
        painter.setFont(font)
        # logical size: a high-DPI pixmap is painted in logical coordinates
        ratio = pixmap.devicePixelRatio()
        bounds = QRect(0, 0, int(pixmap.width() / ratio), int(pixmap.height() / ratio))
        inset = CALLOUT_WIDTH // 2 + 1
        bounds = bounds.adjusted(inset, inset, -inset, -inset)
        for i, (box, boxed) in enumerate(marks, start=1):
            rect = box.adjusted(-CALLOUT_PAD, -CALLOUT_PAD, CALLOUT_PAD, CALLOUT_PAD)
            # a box that runs off the grab (a menu item filling its menu) is
            # pulled inside it, so all four sides stay visible
            rect = rect.intersected(bounds)
            if boxed:
                painter.drawRoundedRect(rect, 3, 3)
            if numbered:
                badge = QRect(rect.left() - 12, rect.top() - 12, 24, 24)
                # a box on the grab's edge would put its badge off the image
                badge.moveLeft(max(badge.left(), bounds.left()))
                badge.moveTop(max(badge.top(), bounds.top()))
                painter.setBrush(CALLOUT_COLOUR)
                painter.setPen(Qt.PenStyle.NoPen)
                painter.drawEllipse(badge)
                painter.setPen(QColor("white"))
                painter.drawText(badge, Qt.AlignmentFlag.AlignCenter, str(i))
                painter.setPen(pen)
                painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.end()

    @staticmethod
    def _draw_clicks(pixmap: QPixmap, clicks: Sequence[Tuple[QRect, str]]) -> None:
        """Mark where the mouse went: a box, a crosshair at the click itself,
        and the gesture written beneath ("Double click", "Alt + Double click")."""
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        font = QFont()
        font.setBold(True)
        font.setPixelSize(13)
        painter.setFont(font)
        metrics = painter.fontMetrics()
        for box, text in clicks:
            painter.setPen(QPen(CALLOUT_LINE, CALLOUT_WIDTH))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(box, 3, 3)
            c = box.center()
            arm = box.width() // 4
            painter.setPen(QPen(CALLOUT_COLOUR, CALLOUT_WIDTH))
            painter.drawLine(c.x() - arm, c.y(), c.x() + arm, c.y())
            painter.drawLine(c.x(), c.y() - arm, c.x(), c.y() + arm)
            # the gesture, on a pill under the box (above it if there is no room)
            width = metrics.horizontalAdvance(text) + 16
            height = metrics.height() + 6
            top = box.bottom() + 8
            if top + height > int(pixmap.height() / pixmap.devicePixelRatio()) - 4:
                top = box.top() - 8 - height
            pill = QRect(c.x() - width // 2, top, width, height)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(CALLOUT_COLOUR)
            painter.drawRoundedRect(pill, height // 2, height // 2)
            painter.setPen(QColor("white"))
            painter.drawText(pill, Qt.AlignmentFlag.AlignCenter, text)
        painter.end()

    # -- lifecycle ----------------------------------------------------------

    def write_manifest(self) -> None:
        path = self.img_root / "manifest.json"
        # merged over what is there, so rendering one page keeps the others
        manifest = json.loads(path.read_text()) if path.exists() else {}
        manifest.update(self.manifest)
        path.write_text(json.dumps(manifest, indent=2) + "\n")
        print(f"manifest: {path}")

    def close(self) -> None:
        self.disconnect()
        self.window.close()
        self.pump(200)
        os.chdir(self._cwd)
        self._tmp.cleanup()


# -- pages ------------------------------------------------------------------


@page("installation")
def render_installation(h: Harness) -> None:
    """The window as it opens on a fresh install: the proof that it runs."""
    h.first_run(True)
    h.show_tab(0)
    h.shot("first-launch")

    # Tools > Create Desktop Shortcut: the menu, open, with the item boxed.
    # A QMenu is its own top-level window, so it is grabbed on its own; the
    # action is not a widget, so its box comes from the menu's own geometry.
    tools = next(a.menu() for a in h.window.menuBar().actions() if a.text() == "Tools")
    tools.popup(h.window.mapToGlobal(QPoint(0, 0)))
    h.pump(300)
    shortcut = next(
        a for a in tools.actions() if a.text().startswith("Create Desktop Shortcut")
    )
    h.shot("tools-menu", target=tools, callout_rects=[tools.actionGeometry(shortcut)])
    tools.close()
    h.pump(200)


@page("getting-started")
def render_getting_started(h: Harness) -> None:
    """Connection tab, the Guided Setup wizard, and the first connection."""
    from fibsem.ui.widgets.guided_setup_dialog import (
        STEP_TITLES,
        GuidedSetupDialog,
    )

    conn = h.connection
    h.first_run(True)
    h.show_tab(0)

    # the offer, and where the manual route starts
    h.shot(
        "connection-tab",
        target=conn,
        callouts=[conn._button_run_wizard, conn.comboBox_configuration],
        numbered=True,
        crop=True,
    )

    # the wizard, one step at a time (modeless, so it can be photographed),
    # filled in as the worked examples the page walks through: an Arctis
    # (compustage) and a pre-tilted-shuttle instrument. The folders are the
    # example's, not this machine's: the defaults would show the checkout and
    # the home directory of whoever ran the harness.
    # The Arctis example runs on the microscope computer (the usual arrangement,
    # address localhost); the shuttle example on a support PC.
    for prefix, model, location, config_name in (
        ("standard", "tfs-hydra", LOCATION_SUPPORT, "Hydra Bay 1"),
        ("arctis", "tfs-arctis", LOCATION_MICROSCOPE, "Arctis Bay 2"),
    ):
        dialog = GuidedSetupDialog(parent=h.window)
        dialog._select_model(model)
        dialog._select_location(location)
        dialog._configuration_dir.setText(EXAMPLE_CONFIG_DIR)
        dialog._experiment_dir.setText(EXAMPLE_EXPERIMENT_DIR)
        dialog.choices.configuration_directory = EXAMPLE_CONFIG_DIR
        dialog.choices.experiment_directory = EXAMPLE_EXPERIMENT_DIR
        dialog._name_edit.setText(config_name)
        dialog.show()
        h.pump(300)
        # numbered as the rail numbers them: the other-devices step is shown
        # only when a plugin offers a device
        shown = [i for i in range(len(STEP_TITLES)) if not dialog._is_skipped(i)]
        for number, index in enumerate(shown, start=1):
            dialog._show_step(index)
            h.pump(200)
            slug = STEP_TITLES[index].lower().replace(" ", "-")
            h.shot(f"guided-setup-{prefix}-{number}-{slug}", target=dialog)
        dialog.close()
        h.pump(200)

    # the manual route: pick a shipped configuration and connect
    h.first_run(False)
    h.select_configuration("sim-arctis")
    h.shot(
        "select-configuration",
        target=conn,
        callouts=[conn.comboBox_configuration, conn.pushButton_connect_to_microscope],
        numbered=True,
        crop=True,
    )
    h.connect("sim-arctis")
    h.shot(
        "connected",
        callouts=[Box(conn._frame_status), Box(h.ui.panel.tabWidget.tabBar())],
        numbered=True,
    )

    # the lie of the land, once connected: every region the guide will name
    h.shot(
        "around-the-window",
        callouts=[
            Box(h.window.menuBar()),
            Box(h.window.tab_widget.tabBar()),
            Box(h.window.view_controller.widget),
            Box(h.ui.panel.tabWidget.tabBar()),
            Box(h.window.status_bar),
            h.window.workflow_controls.run_btn,
        ],
        numbered=True,
    )


@page("imaging")
def render_imaging(h: Harness) -> None:
    """The Image tab: the two panels, the first images, field of view, saving, live."""
    h.first_run(False)
    h.show_tab(0)
    h.connect("sim-arctis")
    iw = h.ui.panel.image_widget
    h.ui.panel.tabWidget.setCurrentWidget(iw)
    h.pump(300)
    panels = h.window.view_controller.widget._all_panels
    sem_panel, fib_panel = panels[0], panels[2]
    settings = iw.image_settings_widget
    # the save path defaults to this checkout's log directory; the example's
    settings.path_edit.setText(EXAMPLE_EXPERIMENT_DIR)
    h.pump()

    # the tab before anything is acquired: beam panel, image panel, the buttons
    h.shot(
        "image-tab",
        target=iw,
        callouts=[
            Box(iw.dual_beam_widget),
            Box(iw.image_group),
            iw.pushButton_take_all_images,
            iw.pushButton_start_acquisition,
        ],
        numbered=True,
        crop=True,
    )

    # first images of the grid, both beams, at the shipped field of view
    iw.acquire_reference_images()
    h.wait_acquisition(iw)
    h.shot("first-images")

    # the view's toolbar, left to right, and the contrast popover it opens
    sem_canvas = h.window.view_controller.sem_canvas
    h.shot(
        "view-toolbar",
        target=sem_panel,
        callouts=[
            sem_canvas.btn_toggle_ruler,
            sem_canvas.btn_contrast,
            sem_canvas.btn_toggle_crosshair,
            sem_canvas.btn_toggle_scalebar,
            sem_canvas.btn_reset_view,
        ],
        numbered=True,
    )
    sem_canvas.btn_contrast.setChecked(True)
    sem_canvas.toggle_contrast()
    h.pump(300)
    h.shot("view-contrast", target=sem_panel)
    sem_canvas.btn_contrast.setChecked(False)
    sem_canvas.toggle_contrast()
    h.pump()

    # the same place at three fields of view, SEM only
    for hfw in (400.0, 150.0, 50.0):
        settings.hfw_spinbox.setValue(hfw)
        iw.acquire_sem_image()
        h.wait_acquisition(iw)
        h.shot(f"sem-{int(hfw)}um", target=sem_panel)
    settings.hfw_spinbox.setValue(150.0)
    iw.acquire_reference_images()
    h.wait_acquisition(iw)
    h.shot("fib-150um", target=fib_panel)

    # the two panels on their own
    h.shot("beam-panel", target=iw.dual_beam_widget)
    h.shot("image-panel", target=iw.image_group)

    # saving: tick save, name the file, box the three controls
    settings.save_image_check.setChecked(True)
    settings.filename_edit.setText("grid-overview")
    h.pump()
    h.shot(
        "save-settings",
        target=iw.image_group,
        callouts=[
            settings.save_image_check,
            settings.path_edit,
            settings.filename_edit,
        ],
        numbered=True,
    )
    settings.save_image_check.setChecked(False)
    h.pump()

    # live acquisition: the green border and the LIVE badge
    iw.toggle_live_acquisition()
    h.pump(2500)
    h.shot("live", callouts=[iw.pushButton_start_acquisition])
    iw.toggle_live_acquisition()
    h.pump(500)


@page("movement")
def render_movement(h: Harness) -> None:
    """The Movement tab, the orientations, click-to-move, and coincidence."""
    import numpy as np

    from fibsem import utils
    from fibsem.structures.settings import BeamType
    from fibsem.ui.widgets.guided_setup_dialog import StageDiagram

    h.first_run(False)
    h.show_tab(0)
    h.connect("sim-arctis")
    mw = h.ui.panel.movement_widget
    iw = h.ui.panel.image_widget
    ctrl = mw.control_widget
    h.ui.panel.tabWidget.setCurrentWidget(mw)
    h.pump(300)
    panels = h.window.view_controller.widget._all_panels
    sem_panel, fib_panel = panels[0], panels[2]
    sem_canvas = h.window.view_controller.sem_canvas
    fib_canvas = h.window.view_controller.fib_canvas
    microscope = h.connection.microscope

    # the tab
    h.shot(
        "movement-tab",
        target=mw,
        callouts=[
            Box(mw.position_widget),
            ctrl.pushButton_move,
            ctrl.pushButton_move_to_sem_orientation,
            ctrl.pushButton_move_to_fib_orientation,
            ctrl.doubleSpinBox_milling_angle,
            ctrl.pushButton_move_to_milling_angle,
            Box(mw.saved_positions_panel),
        ],
        numbered=True,
        crop=True,
    )

    # the three orientations, drawn by the app's own stage diagram at the
    # poses the app itself derives from the shipped configurations: a
    # pre-tilted shuttle and a compustage
    for kind, filename in (
        ("shuttle", "sim-iflm-configuration.yaml"),
        ("compustage", "sim-arctis-configuration.yaml"),
    ):
        demo, _ = utils.setup_session(
            config_path=os.path.join(cfg.SHIPPED_CONFIG_PATH, filename),
            manufacturer="Demo",
            setup_logging=False,
        )
        pre_tilt = float(demo.system.stage.shuttle_pre_tilt)
        reference = demo.stage_movement.orientation("SEM")
        for name in ("SEM", "MILLING", "FIB"):
            pose = demo.stage_movement.orientation(name)
            half_turn = abs(abs(np.degrees(pose.r - reference.r)) % 360 - 180) < 1
            diagram = StageDiagram(pre_tilt=pre_tilt, orientation=name)
            diagram.set_orientation(
                name, stage_tilt=float(np.degrees(pose.t)), mirrored=half_turn
            )
            diagram.resize(560, 240)
            diagram.show()
            h.pump(200)
            h.shot(f"orientation-{kind}-{name.lower()}", target=diagram)
            diagram.close()
        demo.disconnect()

    # click to move: a feature off-centre in the SEM, double-clicked, is centred
    iw.acquire_reference_images()
    h.wait_acquisition(iw)
    image = iw.eb_image
    hgt, wid = image.data.shape[:2]
    x, y = int(wid * 0.70), int(hgt * 0.30)
    h.shot(
        "click-before",
        target=sem_panel,
        clicks=[(h.image_point_rect(sem_canvas, sem_panel, x, y), "Double click")],
    )
    ctrl._on_canvas_double_click(BeamType.ELECTRON, x, y, [])
    h.wait_move(ctrl, iw)
    h.shot("click-after", target=sem_panel)

    # coincidence: the fiducial cross, centred in the SEM, sits off-centre in
    # the FIB by the boot height error; Alt + double-click on it in the FIB
    # brings the two views into coincidence
    microscope.system.sim["sample"]["fiducial"] = True
    microscope._connection.setup_sample_scene()
    iw.acquire_reference_images()
    h.wait_acquisition(iw)
    h.shot("coincidence-before")
    # where the cross sits in the FIB view: the boot height error, seen at the
    # ion column's angle (vertical_move inverts exactly this), below centre
    ib_image = iw.ib_image
    hgt, wid = ib_image.data.shape[:2]
    dy = microscope._connection.sample_scene.coincidence_offset * np.sin(
        np.radians(microscope.system.ion.column_tilt)
    )
    y_cross = int(hgt / 2 + dy / ib_image.metadata.pixel_size.y)
    h.shot(
        "coincidence-click",
        target=fib_panel,
        clicks=[
            (
                h.image_point_rect(fib_canvas, fib_panel, wid // 2, y_cross),
                "Alt + Double click",
            )
        ],
    )
    ctrl._on_canvas_double_click(BeamType.ION, wid // 2, y_cross, ["Alt"])
    h.wait_move(ctrl, iw)
    h.shot("coincidence-after")

    # eucentricity: coincident, but with the surface 30 um above the tilt
    # axis, a tilt to the MILLING orientation swings the cross off centre
    scene = microscope._connection.sample_scene
    scene.tilt_axis_offset = 30e-6
    ctrl.move_to_orientation("MILLING")
    h.wait_move(ctrl, iw)
    h.shot("eucentric-after-tilt")
    scene.tilt_axis_offset = 0.0
    ctrl.move_to_orientation("SEM")
    h.wait_move(ctrl, iw)
    microscope.system.sim["sample"]["fiducial"] = False
    microscope._connection.setup_sample_scene()


@page("milling")
def render_milling(h: Harness) -> None:
    """The Milling tab: a stage, its pattern on the FIB view, a run, the trench."""
    from fibsem import conversions
    from fibsem.structures.settings import Point

    h.first_run(False)
    h.show_tab(0)
    h.connect("sim-arctis")
    iw = h.ui.panel.image_widget
    ctrl = h.ui.panel.movement_widget.control_widget
    mv = h.ui.panel.milling_task_config_widget
    cw = mv.config_widget
    stages_w = cw.milling_stages_widget
    stage_list = stages_w._list
    runner = mv.milling_widget
    panels = h.window.view_controller.widget._all_panels
    fib_panel = panels[2]
    fib_canvas = h.window.view_controller.fib_canvas

    # at the milling angle, with fresh images at the field of view the task
    # will mill at: lamella-sized patterns are hard to see at 150 um
    ctrl.move_to_orientation("MILLING")
    h.wait_move(ctrl, iw)
    iw.image_settings_widget.hfw_spinbox.setValue(80.0)
    iw.acquire_reference_images()
    h.wait_acquisition(iw)
    h.ui.panel.tabWidget.setCurrentWidget(h.ui.panel.milling_tab)
    cw.field_of_view_spinbox.setValue(80.0)
    h.pump(300)

    # the tab before any stage exists
    h.shot(
        "milling-tab",
        target=mv,
        callouts=[
            Box(cw.core_panel),
            Box(cw.alignment_panel),
            Box(cw.acquisition_panel),
            Box(stages_w),
            runner.pushButton_run_milling,
        ],
        numbered=True,
        crop=True,
    )

    # one stage, added with the + button: a rectangle at the beam centre
    stage_list._header.btn_add.click()
    h.pump(500)
    row = stage_list._list.itemWidget(stage_list._list.item(0))
    stage = stage_list.get_stages()[0]
    # a rectangle big enough to see at this field of view
    stage.pattern.width = 20e-6
    stage.pattern.height = 8e-6
    stage_list.select_stage(stage)
    h.pump(300)
    stages_w._pattern_widget.set_pattern(stage.pattern)
    stages_w._on_pattern_changed(stage.pattern)
    h.pump(500)
    from fibsem.ui.widgets.custom_widgets import TitledPanel

    def panel_of(widget):
        while widget is not None and not isinstance(widget, TitledPanel):
            widget = widget.parentWidget()
        return widget

    editor_panels = [
        panel_of(stages_w._milling_widget),
        panel_of(stages_w._pattern_widget),
        panel_of(stages_w._strategy_widget),
    ]
    for panel in editor_panels:
        panel.expand()
    h.pump(300)
    h.shot(
        "stage-row",
        target=stages_w,
        callouts=[
            row.checkbox,
            row.name_edit,
            row.depth_spin,
            row.current_combo,
            row.strategy_combo,
            row.btn_remove,
            stage_list._header.btn_add,
        ],
        numbered=True,
        crop=True,
    )
    h.shot("pattern-on-fib", target=fib_panel)

    # a few of the shapes, each at its shipped size, at the beam centre
    from fibsem.milling.patterning import get_pattern

    for name in ("Rectangle", "Trench", "Fiducial", "MicroExpansion"):
        pattern = get_pattern(name)
        stages_w._pattern_widget.set_pattern(pattern)
        stages_w._on_pattern_changed(pattern)
        h.pump(400)
        h.shot(f"pattern-{name.lower()}", target=fib_panel)
    # a task with two stages: trenches, then micro-expansion cuts beside them
    stage_list._header.btn_add.click()
    h.pump(400)
    stages = stage_list.get_stages()
    for stage_, name, label in (
        (stages[0], "Trench", "Trench"),
        (stages[1], "MicroExpansion", "Micro-expansion"),
    ):
        stage_.name = label
        stage_list.select_stage(stage_)
        h.pump(300)
        pattern = get_pattern(name)
        stages_w._pattern_widget.set_pattern(pattern)
        stages_w._on_pattern_changed(pattern)
        h.pump(400)
    stage_list.refresh_stage(stages[0])
    stage_list.refresh_stage(stages[1])
    h.pump(400)
    h.shot("multi-stage-list", target=stage_list, crop=True)
    h.shot("multi-stage-fib", target=fib_panel)

    # back to the single rectangle for the move and the run
    stage_list.remove_stage(stages[1])
    stage = stages[0]
    stage.name = "Milling Stage 1"
    stage_list.select_stage(stage)
    h.pump(300)
    pattern = get_pattern("Rectangle")
    pattern.width, pattern.height = 20e-6, 8e-6
    stages_w._pattern_widget.set_pattern(pattern)
    stages_w._on_pattern_changed(pattern)
    h.pump(400)
    h.shot(
        "stage-editor",
        target=stages_w._detail_widget,
        callouts=[Box(panel) for panel in editor_panels],
        numbered=True,
        crop=True,
    )

    # moving the pattern: right-click > Move All Patterns Here
    image = iw.ib_image
    hgt, wid = image.data.shape[:2]
    x, y = int(wid * 0.62), int(hgt * 0.42)
    h.shot(
        "pattern-move-click",
        target=fib_panel,
        clicks=[(h.image_point_rect(fib_canvas, fib_panel, x, y), "Right click")],
    )
    point = conversions.image_to_microscope_image_coordinates(
        coord=Point(x=x, y=y), image=image.data, pixelsize=image.metadata.pixel_size.x
    )
    mv._move_patterns(point, move_all=True)
    h.pump(500)
    h.shot("pattern-moved", target=fib_panel)

    # run it: the progress bars and Stop while it mills, then the trench
    runner.run_milling()
    h.pump(2500)
    h.shot("milling-running", callouts=[runner.pushButton_stop_milling])
    waited = 0
    while runner.is_milling and waited < 120000:
        h.pump(250)
        waited += 250
    if runner.is_milling:
        raise RuntimeError("milling did not finish")
    h.pump(500)
    # the trench itself: pattern overlay hidden (the eye button), fresh images
    stage_list._header.btn_eye.setChecked(True)
    h.pump(300)
    iw.acquire_reference_images()
    h.wait_acquisition(iw)
    h.shot("after-milling")
    h.shot("after-milling-fib", target=fib_panel)
    stage_list._header.btn_eye.setChecked(False)
    h.pump(300)

    # the two-stage task run for real, on clean film to the left
    stage_list._header.btn_add.click()
    h.pump(400)
    stages = stage_list.get_stages()
    for stage_, name, label in (
        (stages[0], "Trench", "Trench"),
        (stages[1], "MicroExpansion", "Micro-expansion"),
    ):
        stage_.name = label
        stage_list.select_stage(stage_)
        h.pump(300)
        pattern = get_pattern(name)
        stages_w._pattern_widget.set_pattern(pattern)
        stages_w._on_pattern_changed(pattern)
        stage_list.refresh_stage(stage_)
        h.pump(400)
    stage_list.select_stage(stages[0])
    h.pump(300)
    x, y = int(wid * 0.35), int(hgt * 0.55)
    point = conversions.image_to_microscope_image_coordinates(
        coord=Point(x=x, y=y), image=image.data, pixelsize=image.metadata.pixel_size.x
    )
    mv._move_patterns(point, move_all=True)
    h.pump(500)
    h.shot("multi-stage-before", target=fib_panel)
    runner.run_milling()
    waited = 0
    while (runner.is_milling or waited < 1000) and waited < 240000:
        h.pump(250)
        waited += 250
    if runner.is_milling:
        raise RuntimeError("milling did not finish")
    stage_list._header.btn_eye.setChecked(True)
    h.pump(300)
    iw.acquire_reference_images()
    h.wait_acquisition(iw)
    h.shot("multi-stage-after", target=fib_panel)
    h.shot("multi-stage-after-window")
    stage_list._header.btn_eye.setChecked(False)
    h.pump(300)

    # back to a clean state for whoever renders next
    for stage_ in list(stage_list.get_stages()):
        stage_list.remove_stage(stage_)
    iw.image_settings_widget.hfw_spinbox.setValue(150.0)
    h.pump()
    ctrl.move_to_orientation("SEM")
    h.wait_move(ctrl, iw)


@page("sample-holder")
def render_sample_holder(h: Harness) -> None:
    """The Sample tab: the holder's slots, naming grids, calibrating, moving."""
    from fibsem.structures.settings import FibsemStagePosition

    h.first_run(False)
    h.show_tab(0)
    h.connect("sim-iflm")
    iw = h.ui.panel.image_widget
    ctrl = h.ui.panel.movement_widget.control_widget
    sw = h.ui.panel.sample_widget
    hw = sw.holder_widget
    microscope = h.connection.microscope
    h.ui.panel.tabWidget.setCurrentWidget(sw)
    h.pump(300)

    # the shuttle as shipped: two slots, nothing loaded, nothing calibrated
    row0, row1 = hw._row_widget(0), hw._row_widget(1)
    h.shot(
        "sample-tab",
        target=sw,
        callouts=[hw.facts_label, row0.name_edit, row0.btn_move, hw.btn_calibrate],
        numbered=True,
        crop=True,
        height=220,
    )

    # name the grids in each slot
    for row, name in ((row0, "Grid A"), (row1, "Grid B")):
        row.name_edit.setText(name)
        row.name_edit.editingFinished.emit()
        h.pump(200)
    h.shot("grids-named", target=sw, crop=True, height=220)

    # the calibration wizard, step by step
    hw._on_calibrate()
    dialog = hw._calibration_dialog
    h.pump(300)
    h.shot("calibrate-1-holder", target=dialog)
    dialog._on_next()
    h.pump(200)
    dialog._on_move_to_orientation()
    waited = 0
    while dialog._worker is not None and dialog._worker.is_alive() and waited < 30000:
        h.pump(200)
        waited += 200
    h.pump(500)
    dialog._refresh_orientation_status()
    h.pump(200)
    h.shot("calibrate-2-orientation", target=dialog)
    dialog._on_next()
    h.pump(300)
    dialog._on_capture()
    h.pump(300)
    h.shot("calibrate-3-slot-1", target=dialog)
    dialog._on_next()
    h.pump(300)
    # the second grid sits 4 mm along the shuttle
    microscope.stage.move_relative(FibsemStagePosition(x=4e-3))
    h.pump(500)
    dialog._on_capture()
    h.pump(300)
    h.shot("calibrate-4-slot-2", target=dialog)
    dialog._on_next()
    h.pump(300)
    h.shot("calibrate-5-review", target=dialog)
    dialog._on_next()  # save
    h.pump(500)
    h.shot("slots-calibrated", target=sw, crop=True, height=220)

    # with a grid at every calibrated, occupied slot, a slot move shows the
    # other grid (and the holder between them) at a wide field of view
    microscope._connection.sample_scene.grids_from_holder = True
    iw.image_settings_widget.hfw_spinbox.setValue(2000.0)
    holder = hw.current_holder
    slots = sorted(holder.slots.values(), key=lambda s_: s_.index)
    for slot, name in ((slots[0], "slot-1"), (slots[1], "slot-2")):
        hw._on_move_slot(slot)
        h.wait_move(ctrl, iw)
        iw.acquire_reference_images()
        h.wait_acquisition(iw)
        h.shot(f"at-{name}")
    microscope._connection.sample_scene.grids_from_holder = False
    iw.image_settings_widget.hfw_spinbox.setValue(150.0)
    hw._on_move_slot(slots[0])
    h.wait_move(ctrl, iw)

    # the Arctis: holder plus the autoloader magazine
    h.connect("sim-arctis")
    sw = h.ui.panel.sample_widget
    hw, lw = sw.holder_widget, sw.loader_widget
    ctrl = h.ui.panel.movement_widget.control_widget
    iw = h.ui.panel.image_widget
    h.ui.panel.tabWidget.setCurrentWidget(sw)
    h.pump(300)
    h.shot(
        "sample-tab-arctis",
        target=sw,
        callouts=[Box(hw), Box(lw), lw.btn_scan, hw.btn_calibrate],
        numbered=True,
        crop=True,
        height=760,
    )

    # the working slot's calibration: a grid loaded from the magazine, then the
    # same wizard, for one slot. The simulated grid sits at the stage origin,
    # so it is captured there; a capture elsewhere would move the overviews
    # the grid workflow page renders next, from the same configuration.
    magazine = sorted(lw.loader.slots.values(), key=lambda s_: s_.index)
    lw._on_load(magazine[0])
    waited = 0
    while lw.busy and waited < 60000:
        h.pump(200)
        waited += 200
    if lw.busy:
        raise RuntimeError("the grid did not load")
    ctrl.move_to_orientation("SEM")
    h.wait_move(ctrl, iw)
    hw._on_calibrate()
    dialog = hw._calibration_dialog
    h.pump(300)
    h.shot("calibrate-arctis-1-holder", target=dialog)
    dialog._on_next()
    h.pump(200)
    dialog._on_move_to_orientation()
    waited = 0
    while dialog._worker is not None and dialog._worker.is_alive() and waited < 30000:
        h.pump(200)
        waited += 200
    h.pump(500)
    dialog._refresh_orientation_status()
    dialog._on_next()
    h.pump(300)
    dialog._on_capture()
    h.pump(300)
    h.shot("calibrate-arctis-2-slot", target=dialog)
    dialog._on_next()
    h.pump(300)
    dialog._on_next()  # save
    h.pump(500)
    h.shot("sample-tab-arctis-calibrated", target=hw, crop=True)
    # back to the magazine, so the grid workflow page starts with none loaded
    lw._on_unload(magazine[0])
    waited = 0
    while lw.busy and waited < 60000:
        h.pump(200)
        waited += 200


@page("fluorescence")
def render_fluorescence(h: Harness) -> None:
    """The Fluorescence tab and the FM view, on the simulated Arctis."""
    from fibsem.fm.structures import REFLECTION, ChannelSettings, EmissionFilter

    h.first_run(False)
    h.show_tab(0)
    h.connect("sim-arctis")
    iw = h.ui.panel.image_widget
    ctrl = h.ui.panel.movement_widget.control_widget
    fmc = h.ui.panel.fm_control_widget
    fm = h.connection.microscope.fm
    ocw = fmc.objectiveControlWidget
    quad = h.window.view_controller.widget
    fm_panel = quad._all_panels[1]

    ctrl.move_to_orientation("SEM")
    h.wait_move(ctrl, iw)
    iw.acquire_reference_images()
    h.wait_acquisition(iw)
    h.ui.panel.tabWidget.setCurrentWidget(fmc)
    h.pump(300)

    # the tab as it opens: objective retracted, one channel. The panels live
    # in a scroll area, so they are grabbed from its content widget (which
    # lays out at full height) and the buttons from the tab itself.
    panels_widget = fmc.objectivePanel.parentWidget()
    for panel in (
        fmc.cameraPanel,
        fmc.acquisitionSettingsWidget.autofocus_panel,
    ):
        panel._btn_collapse.setChecked(False)
    fmc.acquisitionSettingsWidget.z_parameters_panel._btn_collapse.setChecked(True)
    h.pump(300)
    h.shot(
        "fluorescence-tab",
        target=panels_widget,
        callouts=[
            Box(fmc.objectivePanel),
            Box(fmc.acquisitionSettingsWidget.channels_panel),
            Box(fmc.acquisitionSettingsWidget.z_parameters_panel),
        ],
        numbered=True,
        crop=True,
    )
    h.shot(
        "fluorescence-buttons",
        target=fmc,
        callouts=[
            fmc.pushButton_acquire_single_image,
            fmc.pushButton_toggle_acquisition,
            fmc.pushButton_acquire_zstack,
            fmc.pushButton_run_autofocus,
        ],
        numbered=True,
    )

    # insert the objective, as the button does once its dialog is answered
    # (the stage is at 0 deg tilt, so no move is needed first)
    ocw._set_objective_actions_enabled(False)
    worker = ocw._insert_objective_worker(None)
    worker.returned.connect(ocw._on_objective_action_finished)
    worker.errored.connect(ocw._on_objective_action_error)
    worker.start()
    waited = 0
    while worker.is_alive() and waited < 30000:
        h.pump(200)
        waited += 200
    h.pump(500)
    # and to its focus position, as Move to Focus Position does (that button
    # confirms a move this large in a dialog)
    fm.objective.move_absolute(fm.objective.focus_position)
    ocw.update_objective_position_labels()
    h.pump(400)
    h.shot("objective-inserted", target=fmc.objectivePanel, crop=True)

    # four channels: reflection and the three lines the simulator's dyes answer
    lines = sorted(fm.filter_set.available_excitation_wavelengths)

    def nearest(target):
        return min(lines, key=lambda w: abs(w - target))

    channels = [
        ChannelSettings(
            name="Reflection",
            excitation_wavelength=nearest(550),
            emission_filter=REFLECTION,
            color="gray",
            exposure_time=0.05,
            power=0.1,
        ),
        ChannelSettings(
            name="DAPI",
            excitation_wavelength=nearest(405),
            emission_filter=EmissionFilter("Fluorescence", multi_band=True),
            color="blue",
            exposure_time=0.1,
            power=0.2,
        ),
        ChannelSettings(
            name="GFP",
            excitation_wavelength=nearest(488),
            emission_filter=EmissionFilter("Fluorescence", multi_band=True),
            color="green",
            exposure_time=0.1,
            power=0.2,
        ),
        ChannelSettings(
            name="mCherry",
            excitation_wavelength=nearest(561),
            emission_filter=EmissionFilter("Fluorescence", multi_band=True),
            color="red",
            exposure_time=0.1,
            power=0.2,
        ),
    ]
    fmc.acquisitionSettingsWidget.channel_settings = channels
    h.pump(400)
    h.shot("channels", target=fmc.acquisitionSettingsWidget.channels_panel, crop=True)

    # Acquire Image takes every channel in the list on one plane,
    # so one press gives the four-channel image the viewer composes
    import glob

    from fibsem.fm.structures import FluorescenceImage
    from fibsem.ui.fm.widgets.fm_image_viewer_widget import FMImageViewerWidget

    quad.set_selected("fm")
    fmc.pushButton_acquire_single_image.click()
    h.wait_fm(fmc)
    # the Microscope tab's FM view shows the frame just taken, one channel
    h.shot("fm-view-live", target=fm_panel)

    # View > Fluorescence Image Viewer: where a multi-channel image is composed
    view = next(a.menu() for a in h.window.menuBar().actions() if a.text() == "View")
    view.popup(h.window.mapToGlobal(QPoint(0, 0)))
    h.pump(300)
    h.shot(
        "view-menu",
        target=view,
        callout_rects=[
            view.actionGeometry(h.window.menu_bar.action_open_fm_image_viewer)
        ],
    )
    view.close()
    h.pump(200)

    # the standalone viewer: load the file the acquisition wrote
    def newest(pattern):
        files = sorted(
            glob.glob(os.path.join(h._tmp.name, pattern)), key=os.path.getmtime
        )
        return files[-1]

    viewer = FMImageViewerWidget(start_directory=h._tmp.name)
    viewer.resize(1180, 700)
    viewer.show()
    h.pump(300)
    viewer.add_image(FluorescenceImage.load(newest("image-*.ome.tiff")))
    h.pump(800)
    vcanvas = viewer.canvas
    h.shot(
        "viewer",
        target=viewer,
        callouts=[
            Box(vcanvas),
            Box(viewer.image_viewer.fm_bar),
            viewer.pushButton_load_image,
        ],
        numbered=True,
    )
    h.shot("composite", target=vcanvas)
    layers = vcanvas.layers
    for layer in layers:
        for other in layers:
            other.visible = other is layer
        vcanvas._recomposite()
        h.pump(300)
        h.shot(f"channel-{layer.name.lower()}", target=vcanvas)
    for layer in layers:
        layer.visible = True
    vcanvas._recomposite()
    h.pump(300)

    # the view's own controls: the channels button and its panel, with colour,
    # opacity, gamma and contrast for the selected channel
    vcanvas._btn_layers.setChecked(True)
    vcanvas._toggle_layers_panel()
    h.pump(400)
    h.shot(
        "fm-view-toolbar", target=vcanvas, callouts=[vcanvas._btn_layers], numbered=True
    )
    h.shot("fm-layers-panel", target=vcanvas._panel)
    vcanvas._btn_layers.setChecked(False)
    vcanvas._toggle_layers_panel()
    h.pump(300)

    # a z-stack: the parameters, then the slice controls under the view
    zp = fmc.acquisitionSettingsWidget.z_parameters_widget
    zp.doubleSpinBox_zmin.setValue(-10.0)
    zp.doubleSpinBox_zmax.setValue(10.0)
    zp.doubleSpinBox_zstep.setValue(2.0)
    h.pump(200)
    h.shot(
        "z-parameters",
        target=fmc.acquisitionSettingsWidget.z_parameters_panel,
        crop=True,
    )
    fmc.acquisitionSettingsWidget.channel_settings = channels[1:3]
    h.pump(300)
    fmc.pushButton_acquire_zstack.click()
    h.wait_fm(fmc)
    stack = FluorescenceImage.load(newest("z-stack-*.ome.tiff"))
    viewer.add_image(stack)
    viewer.display_image(stack)
    # a loaded stack opens in max projection; the slice controls show
    # only with it off
    vcanvas.set_max_projection(False)
    h.pump(800)
    h.shot(
        "z-stack",
        target=vcanvas,
        callouts=[
            vcanvas._z_prev,
            vcanvas._z_slider,
            vcanvas._z_next,
            vcanvas._btn_mip,
        ],
        numbered=True,
    )
    viewer.close()
    h.pump(300)

    # retract, and leave the tab as found
    ocw._set_objective_actions_enabled(False)
    worker = ocw._retract_objective_worker()
    worker.returned.connect(ocw._on_objective_action_finished)
    worker.errored.connect(ocw._on_objective_action_error)
    worker.start()
    waited = 0
    while worker.is_alive() and waited < 30000:
        h.pump(200)
        waited += 200
    h.pump(300)


@page("experiments")
def render_experiments(h: Harness) -> None:
    """Create Experiment, and the window once an experiment is open."""
    from fibsem.applications.autolamella.ui.dialogs.create_experiment import (
        AutoLamellaCreateExperimentWidget,
    )

    h.first_run(False)
    h.show_tab(0)
    h.connect("sim-arctis")

    # the dialog, filled in as the worked example (shown, not accepted: the
    # experiment itself is created in the scratch directory below)
    dialog = AutoLamellaCreateExperimentWidget(parent=h.window)
    dialog.show()
    h.pump(500)
    dialog.lineEdit_experiment_name.setText(EXAMPLE_EXPERIMENT_NAME)
    dialog.lineEdit_experiment_description.setText(
        EXAMPLE_EXPERIMENT_METADATA["description"]
    )
    dialog.lineEdit_experiment_user.setText(EXAMPLE_EXPERIMENT_METADATA["user"])
    dialog.lineEdit_experiment_project.setText(EXAMPLE_EXPERIMENT_METADATA["project"])
    dialog.lineEdit_experiment_organisation.setText(
        EXAMPLE_EXPERIMENT_METADATA["organisation"]
    )
    dialog.lineEdit_experiment_directory.setText(EXAMPLE_EXPERIMENT_DIR)
    h.pump(300)
    h.shot(
        "create-experiment",
        target=dialog,
        callouts=[
            Box(dialog.lineEdit_experiment_name.parentWidget()),
            dialog.lineEdit_experiment_directory,
            dialog.btn_select_protocol,
            dialog.btn_ok,
        ],
        numbered=True,
    )
    dialog.close()
    h.pump(300)

    h.ensure_experiment()
    h.show_tab(0)
    h.pump(300)
    h.shot(
        "experiment-open",
        callouts=[Box(h.window.tab_widget.tabBar()), Box(h.window.status_bar)],
        numbered=True,
    )
    h.ui.panel.tabWidget.setCurrentWidget(h.ui.panel.experiment_tab)
    h.pump(300)
    h.shot("experiment-tab", target=h.ui.panel.experiment_tab, crop=True)


@page("protocols")
def render_protocols(h: Harness) -> None:
    """The Protocol tab: the task list, a task's parameters, Global Edit."""
    from fibsem.applications.autolamella.ui.protocol.dialogs import (
        AutoLamellaGlobalTaskEditDialog,
    )

    h.first_run(False)
    h.show_tab(0)
    h.connect("sim-arctis")
    h.ensure_experiment()
    h.show_main_tab("Protocol")
    editor = h.window.task_widget
    editor.task_list_widget.select("Rough Milling")
    h.pump(500)
    h.shot(
        "protocol-tab",
        callouts=[
            Box(editor.protocol_header),
            Box(editor.task_list_widget),
            Box(editor.task_editor.parameters),
            Box(editor.task_editor.milling),
            editor.pushButton_sync_to_lamella,
            editor.pushButton_open_global_editor,
            editor.pushButton_open_lamella_defaults,
        ],
        numbered=True,
    )

    # the File menu's protocol entries
    file_menu = next(
        a.menu() for a in h.window.menuBar().actions() if a.text().strip() == "File"
    )
    file_menu.popup(h.window.mapToGlobal(QPoint(0, 0)))
    h.pump(300)
    rects = [
        file_menu.actionGeometry(a)
        for a in file_menu.actions()
        if a.text() in ("Load Protocol", "Save Protocol")
    ]
    h.shot("file-menu", target=file_menu, callout_rects=rects, numbered=True)
    file_menu.close()
    h.pump(200)

    # Global Edit, shown rather than run
    dialog = AutoLamellaGlobalTaskEditDialog(h.ui.experiment, parent=h.window)
    dialog.resize(640, 900)
    dialog.show()
    h.pump(400)
    h.shot("global-edit", target=dialog)
    dialog.close()
    h.pump(200)


@page("overview")
def render_overview(h: Harness) -> None:
    """The Overview tab: a tiled SEM overview, positions marked on it, FIB
    overviews at two orientations, and the FM overview tab."""
    from fibsem.applications.autolamella.ui.overview.container import (
        MODALITY_FLUORESCENCE as MODALITY_FM,
    )
    from fibsem.structures.settings import BeamType

    h.first_run(False)
    h.show_tab(0)
    h.connect("sim-arctis")
    h.ensure_experiment()
    iw = h.ui.panel.image_widget
    ctrl = h.ui.panel.movement_widget.control_widget
    ctrl.move_to_orientation("SEM")
    h.wait_move(ctrl, iw)
    h.show_main_tab("Overview")
    container = h.window.overview_tab
    beam_tab = container.beam_tab
    ow = beam_tab.overview
    settings = ow.settings_widget

    def acquire(beam, rows=3, cols=3, hfw_um=400.0):
        settings.combo_beam.set_value(beam)
        settings.grid.spin_rows.setValue(rows)
        settings.grid.spin_cols.setValue(cols)
        settings.spin_hfw.setValue(hfw_um)
        h.pump(200)
        ow._confirm = lambda *_: True  # the confirmation dialog, answered
        ow.acquire()
        waited = 0
        h.pump(500)
        while ow.is_acquiring and waited < 300000:
            h.pump(250)
            waited += 250
        if ow.is_acquiring:
            raise RuntimeError("overview did not finish")
        h.pump(1000)

    # the tab before anything is acquired
    settings.combo_beam.set_value(BeamType.ELECTRON)
    settings.grid.spin_rows.setValue(3)
    settings.grid.spin_cols.setValue(3)
    settings.spin_hfw.setValue(400.0)
    h.pump(300)
    h.shot(
        "overview-tab",
        callouts=[
            Box(settings),
            ow.button_acquire,
            Box(ow.view_strip),
            Box(ow.overview_list),
            Box(beam_tab.lamella_list),
        ],
        numbered=True,
    )

    # a 3 x 3 SEM overview of the grid centre
    acquire(BeamType.ELECTRON)
    h.shot("sem-overview")

    # three positions marked on it, on cells (what "Add New Position Here"
    # does at a right-click)
    for position in h.cell_positions(3):
        ow.position_add_requested.emit(position, None)
        h.pump(400)
    h.pump(500)
    h.shot("positions-marked")

    # the ion beam's view of the same place, at the SEM orientation and at the
    # MILLING orientation: two more entries in the view strip
    # (smaller tiles: the ion beam's tiles step further across the stage
    # than their width, and a 3 x 3 at 400 um runs past the stage limits)
    acquire(BeamType.ION, hfw_um=250.0)
    h.shot("fib-overview-sem-orientation")
    ctrl.move_to_orientation("MILLING")
    h.wait_move(ctrl, iw)
    # at the milling angle the beam grazes the surface, so a row of tiles
    # spans a long way along the stage: one row of three is the strip a
    # milling-orientation overview usually is
    acquire(BeamType.ION, rows=1, cols=3, hfw_um=250.0)
    h.shot("fib-overview-milling-orientation")
    h.shot("view-strip", target=ow.view_strip, crop=True)
    ctrl.move_to_orientation("SEM")
    h.wait_move(ctrl, iw)

    render_external_fm_overview(h, ow, ctrl, iw)

    # the fluorescence overview tab, as it opens (Arctis only)
    container.set_modality(MODALITY_FM)
    h.pump(500)
    fow = container.fm_tab.overview
    h.shot(
        "fm-overview-tab",
        callouts=[fow.button_move_to_fm, fow.button_acquire],
        numbered=True,
    )
    container.set_modality("FIBSEM")
    h.pump(300)


def _external_fm_overview(h: Harness, ctrl, iw) -> Tuple[str, str]:
    """A fluorescence overview of the grid centre as another program would save
    it -- an OME-TIFF with pixel size, channel names and colours, and nothing
    about the camera or the stage -- plus fibsemOS's own copy of the same
    overview, which says where it was taken. Returns (external, own) paths."""
    import numpy as np
    import tifffile

    from fibsem.drivers.demo.devices import REFLECTION, emission_filter_for
    from fibsem.fm.acquisition import acquire_fm_tiled_overview
    from fibsem.fm.structures import ChannelSettings, OverviewParameters

    microscope = h.connection.microscope
    microscope.stage_movement.move_to_device("FM")
    microscope.fm.objective.insert()
    microscope.fm.objective.move_absolute(microscope.fm.objective.focus_position)
    channels = [
        ChannelSettings(
            name="Reflection",
            excitation_wavelength=450,
            emission_filter=REFLECTION,
            power=0.5,
            exposure_time=0.1,
            color="gray",
        ),
        ChannelSettings(
            name="EGFP",
            excitation_wavelength=450,
            emission_filter=emission_filter_for("Fluorescence", {}),
            power=0.5,
            exposure_time=0.1,
            color="green",
        ),
    ]
    result = acquire_fm_tiled_overview(
        microscope, channels, OverviewParameters(rows=3, cols=3, overlap=0.1), None
    )
    microscope.fm.objective.retract()
    microscope.stage_movement.move_to_device("FIBSEM")
    ctrl.move_to_orientation("SEM")
    h.wait_move(ctrl, iw)

    folder = Path(h._tmp.name) / "external-fm"
    folder.mkdir(exist_ok=True)
    own = str(folder / "own-overview.ome.tiff")
    result.image.save(own)
    external = str(folder / "fm-overview.ome.tiff")
    size_um = result.image.metadata.pixel_size_x * 1e6
    tifffile.imwrite(
        external,
        # a quarter turn, as a camera mounted another way round would see it
        np.rot90(np.asarray(result.image.data), axes=(-2, -1)).astype(np.uint16),
        ome=True,
        photometric="minisblack",
        metadata={
            "axes": "CZYX",
            "PhysicalSizeX": size_um,
            "PhysicalSizeY": size_um,
            "Channel": {
                "Name": ["Reflection", "EGFP"],
                "ExcitationWavelength": [465.0, 465.0],
                "Color": [-1, 16711935],  # white, green
            },
        },
    )
    return external, own


def _frame_images(h: Harness, ow, keys, margin: float = 1.8) -> None:
    """Zoom the canvas onto aligned images: an FM overview is a few hundred
    microns, lost in a view framed for the whole stage."""
    import numpy as np

    corners = []
    for key in keys:
        height, width = ow.aligned_images.get(key).rgb.shape[:2]
        corners += [
            ow.aligned_images.pixel_to_canvas(key, x, y)
            for x in (0, width)
            for y in (0, height)
        ]
    xs, ys = np.array(corners).T
    cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
    w, ht = ow.canvas.width(), ow.canvas.height()
    half = max((xs.max() - xs.min()) / w, (ys.max() - ys.min()) / ht) * margin / 2
    ow.canvas.auto_fit = False
    ow.canvas._ax.set_xlim(cx - half * w, cx + half * w)
    ow.canvas._ax.set_ylim(cy + half * ht, cy - half * ht)
    ow.canvas.refresh_detail(force=True)
    ow.canvas.draw()
    h.pump(800)


def _fit_external_image(h: Harness, ow, key: str, truth: str, name: str) -> None:
    """Fit from points, with five pairs where a careful operator would click
    them: each feature's true place, from fibsemOS's own copy, a pixel or two
    off. The dialog is photographed with its pairs, then applied."""
    import numpy as np

    from fibsem.ui.widgets import image_fit_dialog

    record = ow.aligned_images.get(key)
    height, width = record.rgb.shape[:2]
    pixels = [
        (width * fx, height * fy)
        for fx, fy in [(0.2, 0.2), (0.8, 0.25), (0.5, 0.5), (0.25, 0.8), (0.75, 0.75)]
    ]
    # the file is a quarter turn of fibsemOS's copy: its (x, y) is the copy's
    # (width - y, x)
    truth_width = ow.aligned_images.get(truth).rgb.shape[1]
    rng = np.random.default_rng(1)
    targets = [
        np.array(ow.aligned_images.pixel_to_canvas(truth, truth_width - y, x))
        + rng.normal(0, 1.5, 2)
        for x, y in pixels
    ]
    # the dialog takes the overview's points in its tile's own pixels
    canvas_key, tile = ow._reference_tile_for_fit(key)

    def to_canvas(x, y):
        return np.array(ow._tile_pixel_to_canvas(canvas_key, tile, x, y))

    origin = to_canvas(0, 0)
    inverse = np.linalg.inv(
        np.column_stack([to_canvas(1, 0) - origin, to_canvas(0, 1) - origin])
    )
    references = [tuple(inverse @ (t - origin)) for t in targets]

    def answer(dialog):
        for p, r in zip(pixels, references):
            dialog.add_pair(p, r)
        dialog.resize(1300, 750)
        dialog.show()
        h.pump(800)
        h.shot(name, target=dialog)
        dialog.close()
        return QDialog.DialogCode.Accepted

    original = image_fit_dialog.ImageFitDialog.exec
    image_fit_dialog.ImageFitDialog.exec = answer
    try:
        ow._fit_aligned_image(key)
    finally:
        image_fit_dialog.ImageFitDialog.exec = original
    h.pump(800)


def render_external_fm_overview(h: Harness, ow, ctrl, iw) -> None:
    """An FM overview from another program (a METEOR's, say) laid over the SEM
    overview and then the ion beam's at the milling angle, each lined up with
    Fit from points: the Overview page's sections 6 and 7."""
    from fibsem.structures.settings import BeamType
    from fibsem.ui.widgets.fm_import_dialog import ImportImageDialog
    from fibsem.ui.widgets.overview_widget import OverviewView

    external, own = _external_fm_overview(h, ctrl, iw)
    # an imported image is kept in the folder of the grid on the stage: load
    # one, and give the experiment its record, as the Grids tab does
    stage = h.connection.microscope.sample_handling
    stage.ensure_loaded(stage.grid_inventory()[0].name)
    h.ensure_experiment().sync_grids_from_inventory(stage)
    sem = OverviewView(BeamType.ELECTRON, "SEM")
    milling = OverviewView(BeamType.ION, "MILLING")
    ow.show_view(sem)
    h.pump(500)

    # where Load... is: the Align panel, open
    ow.btn_align.click()
    h.pump(500)
    h.shot(
        "external-fm-align-panel",
        callouts=[ow.btn_align, ow.aligned_image_panel.btn_load],
        numbered=True,
    )

    def imported(shoot: bool) -> str:
        def answer(dialog):
            if shoot:
                dialog.resize(900, 700)
                dialog.show()
                h.pump(800)
                h.shot("external-fm-import-dialog", target=dialog)
                dialog.close()
            return QDialog.DialogCode.Accepted

        original = ImportImageDialog.exec
        ImportImageDialog.exec = answer
        try:
            key = ow.open_aligned_image(external)
        finally:
            ImportImageDialog.exec = original
        if key is None:
            raise RuntimeError("the external FM overview did not import")
        h.pump(800)
        return key

    # fibsemOS's own copy, placed where it was taken: the answer the operator's
    # clicks are made against, never shown
    truth = ow.load_aligned_image(own)
    if truth is None:
        raise RuntimeError("fibsemOS's own FM overview could not be placed")
    ow.aligned_images.set_visible(truth, False)
    ow.btn_align.click()

    key = imported(shoot=True)
    _frame_images(h, ow, [key, truth])
    h.shot("external-fm-sem-imported")
    _fit_external_image(h, ow, key, truth, "external-fm-sem-fit-dialog")
    h.shot("external-fm-sem-fitted")
    ow.remove_aligned_image(key, announce=False)

    # the same file on the ion beam's overview at the milling angle
    ow.show_view(milling)
    h.pump(800)
    key = imported(shoot=False)
    _frame_images(h, ow, [key, truth])
    h.shot("external-fm-fib-imported")
    _fit_external_image(h, ow, key, truth, "external-fm-fib-fit-dialog")
    h.shot("external-fm-fib-fitted")
    ow.remove_aligned_image(key, announce=False)
    ow.remove_aligned_image(truth, announce=False)
    ow.show_view(sem)
    ow.canvas.reset_view()
    h.pump(500)


@page("lamella")
def render_lamella(h: Harness) -> None:
    """A lamella: the Experiment tab's list, the Lamella tab's cards and
    editor, a card's actions, and the Review sub-tab."""
    h.first_run(False)
    h.show_tab(0)
    h.connect("sim-arctis")
    ctrl = h.ui.panel.movement_widget.control_widget
    iw = h.ui.panel.image_widget
    ctrl.move_to_orientation("SEM")
    h.wait_move(ctrl, iw)
    lamellae = h.ensure_lamellae(3)

    # the Experiment tab: the list, + to add at the current position, and the
    # selected lamella's details
    h.show_main_tab("Microscope")
    h.ui.panel.tabWidget.setCurrentWidget(h.ui.panel.experiment_tab)
    h.ui.panel.experiment_tab.lamella_list.select(lamellae[0].name) if hasattr(
        h.ui.panel.experiment_tab.lamella_list, "select"
    ) else None
    h.pump(400)
    h.shot("experiment-tab", target=h.ui.panel.experiment_tab, crop=True, height=520)

    # the Lamella tab: cards on the left, the selected lamella's own task
    # configuration and its images on the right
    h.show_main_tab("Lamella")
    cards = h.window.lamella_tab.cards
    editor = h.window.lamella_tab.editor
    h.window.lamella_tab.select(lamellae[0])
    h.window.lamella_tab.show_lamella(lamellae[0])
    h.pump(600)
    editor.listWidget_selected_task.select("Rough Milling")
    h.pump(600)
    h.shot(
        "lamella-tab",
        callouts=[
            Box(cards),
            Box(editor.listWidget_selected_task),
            Box(editor.task_editor.parameters),
            editor.pushButton_apply_to_other,
        ],
        numbered=True,
    )

    # one card's actions menu
    from fibsem.applications.autolamella.ui.lamella.cards import LamellaCardWidget

    card = cards.findChildren(LamellaCardWidget)[0]
    menu = card._btn_actions.menu()
    menu.popup(card._btn_actions.mapToGlobal(QPoint(0, card._btn_actions.height())))
    h.pump(300)
    h.shot("card-actions", target=menu)
    menu.close()
    h.pump(200)
    h.shot(
        "card",
        target=card,
        callouts=[card._btn_actions],
        numbered=True,
    )

    # the Review sub-tab: task images, empty before a task has run
    right_tabs = h.window.lamella_tab.history.parentWidget()
    while right_tabs is not None and not hasattr(right_tabs, "setCurrentWidget"):
        right_tabs = right_tabs.parentWidget()
    right_tabs.setCurrentWidget(h.window.lamella_tab.history)
    h.pump(400)
    h.shot("review-tab", target=h.window.lamella_tab.history, crop=True, height=300)
    right_tabs.setCurrentIndex(0)
    h.pump(200)


@page("tasks")
def render_tasks(h: Harness) -> None:
    """The task types on offer, and the shipped workflow's task list."""
    from fibsem.applications.autolamella.workflows.tasks import get_tasks
    from fibsem.ui.widgets.workflow.add_task_dialog import AddTaskDialog

    h.first_run(False)
    h.show_tab(0)
    h.connect("sim-arctis")
    h.ensure_lamellae(3)

    # the Add Task dialog, with its list of task types open
    dialog = AddTaskDialog(
        {task_type: cls.config_cls for task_type, cls in get_tasks().items()},
        h.ui.experiment.task_protocol.task_config,
        parent=h.window,
    )
    # the example plugin installed for development is not part of the product
    combo = dialog.type_combo
    for i in reversed(range(combo.count())):
        if "EXAMPLE" in str(combo.itemData(i)):
            combo.removeItem(i)
    dialog.show()
    h.pump(400)
    h.shot("add-task", target=dialog)
    dialog.type_combo.showPopup()
    h.pump(400)
    popup = dialog.type_combo.view().window()
    h.shot("task-types", target=popup)
    dialog.type_combo.hidePopup()
    dialog.close()
    h.pump(200)

    # the shipped protocol's workflow as the Workflow tab lists it
    h.show_main_tab("Workflow")
    ww = h.window.workflow_tab.lamella_workflow_widget
    h.pump(400)
    h.shot("starting-workflow", target=ww.workflow, crop=True)


def _proposal_up(proposals) -> Tuple[str, Optional[str]]:
    """The kind of proposal the prompt bar shows now, and which milling config
    when it is a pass of a loop (``milling``, ``spot_burn``)."""
    shown = getattr(proposals, "_loop_proposal", None)
    if shown is not None:
        proposal = shown[2]
        config = proposal.values.get("milling_config")
        return proposal.kind, getattr(config, "name", None)
    shown = getattr(proposals, "_widget_proposal", None)
    if shown is not None:
        return shown[2].kind, None
    return "state", None


@page("workflows")
def render_workflows(h: Harness) -> None:
    """The Workflow tab, a supervised run with its prompts, and the Grids view."""
    from fibsem.applications.autolamella.ui.workflow import tab as main_module

    h.first_run(False)
    h.show_tab(0)
    h.connect("sim-arctis")
    ctrl = h.ui.panel.movement_widget.control_widget
    iw = h.ui.panel.image_widget
    ctrl.move_to_orientation("SEM")
    h.wait_move(ctrl, iw)
    lamellae = h.ensure_lamellae(3)
    h.show_main_tab("Workflow")
    ww = h.window.workflow_tab.lamella_workflow_widget

    # one lamella, the first two tasks
    ww.lamella_list.set_all_selected(False)
    ww.lamella_list._row(0).checkbox.setChecked(True)
    ww.workflow.set_all_selected(False)
    for i in (0, 1):
        ww.workflow._row(i).checkbox.setChecked(True)
    h.pump(400)
    h.shot(
        "workflow-tab",
        callouts=[
            Box(ww.lamella_list),
            ww.btn_settings,
            Box(ww.workflow),
            h.window.workflow_controls.run_btn,
        ],
        numbered=True,
    )
    row = ww.workflow._row(2)
    h.shot(
        "task-row",
        target=row,
        callouts=[
            row.checkbox,
            row.btn_attention,
            row.btn_edit,
        ],
        numbered=True,
    )

    # run it, supervised: the preflight dialog is answered, each prompt is
    # photographed on the way and then answered
    main_module.confirm_run_workflow_dialog = lambda *_args, **_kwargs: True
    # the completion summary is modal; it is shown by hand below instead
    h.ui.run_view.show_summary = lambda: None
    seen = set()

    def run_selected(task_indices, queue_shots=False):
        # the lists rebuild after a run, so both selections are made afresh
        ww.lamella_list.set_all_selected(False)
        ww.lamella_list._row(0).checkbox.setChecked(True)
        ww.workflow.set_all_selected(False)
        for i in task_indices:
            ww.workflow._row(i).checkbox.setChecked(True)
        h.pump(300)
        h.show_main_tab("Workflow")
        h.window.workflow_controls.run_btn.click()
        answered_milling = set()
        waited = 0
        h.pump(1500)
        if not h.ui.session.runner.is_running:
            raise RuntimeError(f"workflow did not start for tasks {task_indices}")
        while (h.ui.session.runner.is_running or waited < 2000) and waited < 1200000:
            h.pump(250)
            waited += 250
            if h.ui.run_relay.hold is None:
                continue
            h.pump(1200)
            if queue_shots:
                # the queue mid-run: one item active, one still to come, and a
                # pending item's actions
                queue_shots = False
                h.show_main_tab("Workflow")
                h.pump(400)
                h.shot(
                    "queue-running",
                    callouts=[Box(h.window.workflow_tab.timeline)],
                    numbered=True,
                )
                progress = h.window.workflow_tab.timeline
                pending = None
                for i in range(len(progress._outer._steps)):
                    menu = progress.build_row_menu(i)
                    if menu is not None and any(
                        a.text() == "Remove from queue" and a.isEnabled()
                        for a in menu.actions()
                    ):
                        pending = (i, menu)
                        break
                if pending is not None:
                    i, menu = pending
                    menu.popup(h.window.mapToGlobal(QPoint(900, 300)))
                    h.pump(300)
                    h.shot("queue-row-menu", target=menu)
                    menu.close()
                    h.pump(200)
            kind, key = _proposal_up(h.ui.proposals)
            # a milling prompt is one image per task, the others one each
            shot_name = f"prompt-{kind.lower()}"
            if kind == "milling" and key:
                shot_name += "-" + key.lower().replace(" ", "-")
            if shot_name not in seen:
                if not seen:
                    h.shot(
                        "attention-required",
                        callouts=[h.window.workflow_controls.attention_btn],
                        numbered=True,
                    )
                seen.add(shot_name)
                h.show_main_tab("Microscope")
                h.ui.panel.tabWidget.setCurrentWidget(h.ui.panel.experiment_tab)
                h.pump(500)
                buttons = [
                    b
                    for b in (h.ui.panel.prompt_bar.yes, h.ui.panel.prompt_bar.no)
                    if b.isVisible()
                ]
                h.shot(
                    shot_name,
                    callouts=[Box(h.ui.panel.prompt_bar.message), *buttons],
                    numbered=True,
                )
            # a milling prompt comes back after the run (Yes = Run Milling
            # again, No = Continue): Yes once per task, then Continue
            if kind == "milling" and key in answered_milling:
                h.ui.panel.prompt_bar.no.click()
            else:
                if kind == "milling":
                    answered_milling.add(key)
                h.ui.panel.prompt_bar.yes.click()
            h.pump(800)
        if h.ui.session.runner.is_running:
            raise RuntimeError("workflow did not finish")
        h.pump(1500)

    def lamella_tab_shot(name, task):
        h.show_main_tab("Lamella")
        editor = h.window.lamella_tab.editor
        h.window.lamella_tab.select(lamellae[0])
        h.window.lamella_tab.show_lamella(lamellae[0])
        h.pump(500)
        editor.listWidget_selected_task.select(task)
        h.pump(800)
        h.shot(name)

    # the first two tasks: position and fiducial
    run_selected((0, 1))
    from fibsem.ui.widgets.workflow_summary_dialog import WorkflowSummaryDialog

    summary_dialog = WorkflowSummaryDialog(
        h.ui.session.runner.last_summary, parent=h.window
    )
    summary_dialog.show()
    h.pump(500)
    h.shot("workflow-summary", target=summary_dialog)
    summary_dialog.close()
    h.pump(300)
    lamella_tab_shot("lamella-after-fiducial", "Mill Fiducial")

    # then rough milling and polishing
    run_selected((2, 3), queue_shots=True)
    lamella_tab_shot("lamella-after-polishing", "Polishing")
    h.show_main_tab("Workflow")
    h.pump(300)
    h.shot("workflow-finished")


@page("grid-workflow")
def render_grid_workflow(h: Harness) -> None:
    """Grid screening on the simulated Arctis: the working slot's calibration
    on the Sample tab, the shipped grid tasks on the Protocol tab, the
    inventory and naming on the Grids tab, a run over two grids from the
    Workflow tab's Grids view, then the verdict, note and report."""
    from qtpy.QtGui import QTextCursor
    from qtpy.QtWidgets import QDialog, QInputDialog, QMenu, QPlainTextEdit

    from fibsem.applications.autolamella.tools import grid_report_html
    from fibsem.applications.autolamella.ui.common.lamella_display import (
        add_verdict_actions,
        mark_current_verdict,
    )
    from fibsem.applications.autolamella.ui.workflow import (
        preflight as preflight_module,
    )
    from fibsem.applications.autolamella.ui.workflow import tab as main_module
    from fibsem.ui.widgets.workflow.timeline import StepStatus
    from fibsem.ui.widgets.workflow_summary_dialog import WorkflowSummaryDialog
    from fibsem.workflows.grid.imaging import (
        BeamOverviewGridTaskConfig,
    )
    from fibsem.workflows.quality import Verdict

    h.first_run(False)
    h.show_tab(0)
    h.connect("sim-arctis")
    h.ensure_experiment()
    ctrl = h.ui.panel.movement_widget.control_widget
    iw = h.ui.panel.image_widget
    ctrl.move_to_orientation("SEM")
    h.wait_move(ctrl, iw)

    # -- calibrating the working slot, on the Sample tab ---------------------
    # Photographed at the capture step and closed: the Sample holder page goes
    # through the whole calibration.
    sw = h.ui.panel.sample_widget
    hw = sw.holder_widget
    h.ui.panel.tabWidget.setCurrentWidget(sw)
    h.pump(300)
    hw._on_calibrate()
    dialog = hw._calibration_dialog
    h.pump(300)
    dialog._on_next()
    h.pump(200)
    dialog._on_move_to_orientation()
    waited = 0
    while dialog._worker is not None and dialog._worker.is_alive() and waited < 30000:
        h.pump(200)
        waited += 200
    h.pump(500)
    dialog._refresh_orientation_status()
    dialog._on_next()
    h.pump(300)
    h.shot("calibrate-working-slot", target=dialog)
    dialog.close()
    h.pump(300)

    # -- the grid tasks, on the Protocol tab's Grid page --------------------
    # the shipped protocol's own, unedited
    h.show_main_tab("Protocol")
    editor = h.window.task_widget
    editor.protocol_tabs.setCurrentIndex(1)
    h.pump(300)
    gp = editor.grid_protocol
    if list(gp.task_names) != ["SEM Overview", "FIB Overview"]:
        raise RuntimeError(f"the shipped grid tasks changed: {gp.task_names}")
    gp.task_list.select("SEM Overview")
    h.pump(500)
    h.shot(
        "protocol-grid-page",
        callouts=[
            Box(editor.protocol_tabs.tabBar()),
            Box(gp.task_list),
            Box(gp.editor_panel),
        ],
        numbered=True,
    )

    # one row and column more than ships is past the Arctis stage's reach:
    # the page says so as it is sized, then it is sized back
    beam_editor = gp.editor_panel.editor_for(BeamOverviewGridTaskConfig.task_type)

    def size(tiles: int) -> None:
        settings = beam_editor.settings.get_settings()
        settings.nrows = settings.ncols = tiles
        beam_editor.settings.update_from_settings(settings)
        gp._on_editor_changed()
        h.pump(300)

    reach = gp.editor_panel.reach_label
    size(4)
    if reach.isHidden():
        raise RuntimeError("no reach warning for a 4 x 4 SEM overview")
    # padded, so the box round the warning is not cut at the panel's edge
    h.shot(
        "protocol-grid-reach",
        target=gp.editor_panel,
        callouts=[Box(reach)],
        crop=True,
    )
    size(3)
    if not reach.isHidden():
        raise RuntimeError("the reach warning stayed for the shipped 3 x 3")

    # -- the inventory, on the Grids tab -------------------------------------
    h.show_main_tab("Grids")
    gt = h.window.grids_tab
    h.pump(300)
    gt._on_run_inventory()
    waited = 0
    while gt.busy and waited < 30000:
        h.pump(200)
        waited += 200
    h.pump(800)
    grids = list(h.ui.experiment.grids)
    if len(grids) < 3:
        raise RuntimeError(f"inventory found {len(grids)} grids, expected 3")

    # a card's menu: the grid's name and note, and on an Arctis its exchange
    card = gt.cards.card_for(grids[0])
    menu = card._btn_actions.menu()
    menu.popup(card._btn_actions.mapToGlobal(QPoint(0, card._btn_actions.height())))
    h.pump(300)
    h.shot("grid-card-actions", target=menu)
    menu.close()
    h.pump(200)

    # named before their first run, as the page says: the run fixes them
    for grid, name in zip(grids, ("Grid A", "Grid B", "Grid C")):
        gt._on_rename(grid, name)
        h.pump(200)
    if [g.name for g in grids] != ["Grid A", "Grid B", "Grid C"]:
        raise RuntimeError(f"renaming failed: {[g.name for g in grids]}")
    gt.cards._on_card_clicked(grids[0])
    h.pump(400)
    h.shot(
        "grids-tab-inventory",
        callouts=[Box(gt.cards), gt.btn_inventory, Box(gt.results_widget)],
        numbered=True,
    )

    # -- selecting grids and tasks, on the Workflow tab's Grids view ---------
    h.show_main_tab("Workflow")
    left = h.window.workflow_tab.left_tabs
    gw = h.window.workflow_tab.grid_workflow_widget
    left.setCurrentWidget(gw)
    h.pump(400)
    gw.refresh()
    gw.set_all_grids_selected(False)
    for row in list(gw._grid_rows.values())[:2]:
        row.checkbox.setChecked(True)
    gw.set_all_tasks_selected(True)
    h.pump(400)
    h.shot(
        "grids-view",
        callouts=[
            Box(left.tabBar()),
            Box(gw.grid_list),
            Box(gw.task_list),
            gw.btn_screen_all,
            h.window.workflow_controls.run_btn,
        ],
        numbered=True,
    )

    # Run: the preflight is photographed, then accepted; the completion
    # summary is modal, so it is shown by hand afterwards
    def preflight(dialog):
        # the output line names the scratch directory; the worked example's
        # experiment lives on the support PC
        from qtpy.QtWidgets import QLabel

        for label in dialog.findChildren(QLabel):
            if label.text().startswith("Output:"):
                label.setText(
                    f"Output: {EXAMPLE_EXPERIMENT_DIR}\\{EXAMPLE_EXPERIMENT_NAME}"
                    "\\grids\\<grid>\\"
                )
        dialog.show()
        h.pump(400)
        screen_all = dialog.windowTitle() == "Screen all grids"
        name = "screen-all-preflight" if screen_all else "run-preflight"
        h.shot(name, target=dialog)
        dialog.hide()
        return (
            QDialog.DialogCode.Rejected if screen_all else QDialog.DialogCode.Accepted
        )

    preflight_module.GridRunPreflightDialog.exec = preflight
    h.ui.run_view.show_summary = lambda: None
    h.window.workflow_controls.run_btn.click()
    h.pump(1500)
    if not h.ui.session.runner.is_running:
        raise RuntimeError("grid workflow did not start")
    # the queue mid-run: the first grid done, the second exchanged in and
    # its first task under way (steps: load + 2 tasks per grid)
    waited = 0
    queue_shot = False
    while h.ui.session.runner.is_running and waited < 1200000:
        h.pump(250)
        waited += 250
        if queue_shot:
            continue
        steps = h.window.workflow_tab.timeline._outer._steps
        if len(steps) > 4 and steps[4].status is StepStatus.ACTIVE:
            h.pump(1500)
            h.shot(
                "queue-running",
                callouts=[Box(h.window.workflow_tab.timeline)],
                numbered=True,
            )
            queue_shot = True
    if h.ui.session.runner.is_running:
        raise RuntimeError("grid workflow did not finish")
    if not queue_shot:
        raise RuntimeError("the run never showed its second grid active")
    h.pump(1500)
    h.shot("run-finished")
    summary_dialog = WorkflowSummaryDialog(
        h.ui.session.runner.last_summary, parent=h.window
    )
    summary_dialog.show()
    h.pump(500)
    h.shot("run-summary", target=summary_dialog)
    summary_dialog.close()
    h.pump(300)

    # Screen all grids: the dialog only, at its review (the simulated magazine
    # is scanned); the run above already screened them
    def screen_all(dialog):
        dialog.show()
        waited = 0
        while dialog.stage_name == "reading" and waited < 10000:
            h.pump(100)
            waited += 100
        preflight(dialog)
        return QDialog.DialogCode.Rejected

    main_module.ScreenGridsDialog.exec = screen_all
    gw.btn_screen_all.click()
    h.pump(500)

    # -- the results, on the Grids tab ----------------------------------------
    h.show_main_tab("Grids")
    gt.refresh()
    h.pump(300)
    # select_grid shows the selection but does not tell the results panel
    # (a click toggles, and this card is already selected from above)
    first = h.ui.experiment.grids[0]
    card = gt.cards.card_for(first)

    # the verdict, a person's: the icon beside the grid's name
    menu = QMenu(card)
    mark_current_verdict(add_verdict_actions(menu), first.quality.verdict)
    menu.popup(card._btn_quality.mapToGlobal(card._btn_quality.rect().bottomLeft()))
    h.pump(300)
    h.shot("grid-verdict-menu", target=menu)
    menu.close()
    h.pump(200)
    card.set_quality(Verdict.GOOD)

    # the note, from the card's menu: the dialog is modal, so it is built from
    # the card's own arguments, photographed and answered
    note = "Thin ice in the centre squares.\nCracked along the top edge."
    real_multiline = QInputDialog.getMultiLineText

    def multiline(parent, title, label, text=""):
        dialog = QInputDialog(parent)
        dialog.setWindowTitle(title)
        dialog.setLabelText(label)
        dialog.setOption(QInputDialog.InputDialogOption.UsePlainTextEditForTextInput)
        dialog.setTextValue(note)
        dialog.show()
        h.pump(300)
        # shown as typed: the dialog selects all of it as it opens
        dialog.findChild(QPlainTextEdit).moveCursor(QTextCursor.MoveOperation.End)
        h.pump(100)
        h.shot("grid-note", target=dialog)
        dialog.close()
        return note, True

    QInputDialog.getMultiLineText = multiline
    try:
        card._on_edit_note()
    finally:
        QInputDialog.getMultiLineText = real_multiline
    h.pump(300)
    if first.description != note:
        raise RuntimeError("the note was not kept")

    gt.cards.select_grid(first)
    gt.results_widget.set_grid(first)
    h.pump(600)
    rows = [r for r in gt.results_widget.rows if getattr(r, "tile", None) is not None]
    if not rows:
        states = [
            (getattr(r, "state", None) and r.state.name, getattr(r, "thumbnail", None))
            for r in gt.results_widget.rows
        ]
        raise RuntimeError(f"no result tiles after the run: {states}")
    h.shot(
        "grids-tab-results",
        callouts=[Box(gt.cards), Box(gt.results_widget), rows[0].tile],
        numbered=True,
    )
    rows[0].tile.clicked.emit(rows[0].tile._filepath)
    # The image viewer reads the stitched overview off the GUI thread.
    from fibsem.ui.widgets import image_viewer_dialog

    dialog = getattr(rows[0].window(), image_viewer_dialog._DIALOG_ATTRIBUTE, None)
    if dialog is None:
        raise RuntimeError("the image viewer did not open")
    for _ in range(50):
        h.pump(100)
        if dialog.viewer.image is not None:
            break
    else:
        raise RuntimeError("the overview never loaded in the image viewer")
    h.shot("overview-dialog", target=dialog)
    dialog.close()
    h.pump(300)

    # -- the report, from Tools -> Reporting ---------------------------------
    # The cover names the experiment folder, which is the scratch directory;
    # the worked example's is on the support PC. The page opens in the
    # desktop's browser, so its path is kept instead, and two pages of the PDF
    # printed beside it drawn.
    real_collect = grid_report_html.collect_grid_report

    def collect(*args, **kwargs):
        report = real_collect(*args, **kwargs)
        report.experiment_path = f"{EXAMPLE_EXPERIMENT_DIR}\\{EXAMPLE_EXPERIMENT_NAME}"
        return report

    written: List[str] = []
    grid_report_html.collect_grid_report = collect
    gt.open_report = written.append
    try:
        h.window.menu_bar.action_generate_grid_report.trigger()
        waited = 0
        while not written and waited < 120000:
            h.pump(250)
            waited += 250
    finally:
        grid_report_html.collect_grid_report = real_collect
        del gt.open_report
    if not written:
        raise RuntimeError("the grid screening report was not written")
    import fitz

    printed = Path(written[0]).with_suffix(".pdf")
    if not printed.exists():
        raise RuntimeError("no browser printed the grid screening report to a PDF")
    pdf = fitz.open(str(printed))
    pages = [p.get_text() for p in pdf]
    grid_page = next(
        (i for i, text in enumerate(pages) if i > 0 and first.name in text), None
    )
    if grid_page is None:
        raise RuntimeError(f"no page for {first.name} in the report")
    for index, name in ((0, "report-cover"), (grid_page, "report-grid")):
        path = h.img_root / h._page / f"{name}.png"
        pdf[index].get_pixmap(dpi=96).save(str(path))
        h.manifest[h._page].append(path.name)
    pdf.close()

    # back to the lamella pages, so the next page starts where it expects
    h.show_main_tab("Workflow")
    left.setCurrentIndex(0)
    editor.protocol_tabs.setCurrentIndex(0)
    h.pump(300)


@page("correlation")
def render_correlation(h: Harness) -> None:
    """Spot burn fiducials and the correlation workflow (Arctis): the two
    tasks in the protocol, the supervised burn, the fluorescence stack, and
    the correlation dialog from the Lamella tab through to the accepted POI."""
    import copy
    import itertools

    import numpy as np
    from scipy import ndimage as ndi

    from fibsem.applications.autolamella.ui.workflow import tab as main_module
    from fibsem.applications.autolamella.workflows.tasks.acquire_fluorescence import (
        AcquireFluorescenceImageConfig,
    )
    from fibsem.correlation.structures import PointType
    from fibsem.fm.structures import (
        REFLECTION,
        ChannelSettings,
        EmissionFilter,
        ZParameters,
    )
    from fibsem.structures.attention import Attention
    from fibsem.structures.settings import BeamType, ImageSettings, Point
    from fibsem.ui.correlation.widgets import correlation_tab_widget as ctw
    from fibsem.workflows.site_tasks.spot_burn import (
        SpotBurnFiducialTaskConfig,
    )
    from fibsem.workflows.task_config import TaskPlan

    h.first_run(False)
    h.show_tab(0)
    h.connect("sim-arctis")
    lamellae = h.ensure_lamellae(3)
    experiment = h.ui.experiment
    protocol = experiment.task_protocol

    # -- the two tasks in the protocol -------------------------------------
    SPOT, FMTASK = "Spot Burn Fiducial", "Acquire Fluorescence Image"
    fm = h.ui.microscope.fm
    lines = sorted(fm.filter_set.available_excitation_wavelengths)

    def nearest(target):
        return min(lines, key=lambda v: abs(v - target))

    channels = [
        ChannelSettings(
            name="Reflection",
            excitation_wavelength=nearest(550),
            emission_filter=REFLECTION,
            color="gray",
        ),
        ChannelSettings(
            name="GFP",
            excitation_wavelength=nearest(488),
            emission_filter=EmissionFilter("Fluorescence", multi_band=True),
            color="green",
        ),
    ]
    # an asymmetric layout, so the pairs are unambiguous when the FM view is
    # rotated or mirrored against the FIB view. Short in y: at the milling
    # angle the FIB view is foreshortened, and a tall layout spreads the marks
    # past the FM field.
    points = [Point(0.3, 0.42), Point(0.7, 0.4), Point(0.65, 0.6), Point(0.35, 0.56)]
    if SPOT not in protocol.task_config:
        tasks = protocol.workflow_config.tasks
        setup, fiducial = tasks[0].name, tasks[1].name
        burn = SpotBurnFiducialTaskConfig(
            task_name=SPOT,
            coordinates=points,
        )
        burn.reference_imaging.field_of_view1 = 100e-6
        acquire = AcquireFluorescenceImageConfig(
            task_name=FMTASK,
            channel_settings=channels,
            zparams=ZParameters(zmin=-2e-6, zmax=2e-6, zstep=1e-6),
        )
        for focus_pass in acquire.autofocus_settings.passes:
            focus_pass.enabled = False  # the sim's autofocus is a no-op; skip the sweep
        for config in (burn, acquire):
            protocol.task_config[config.task_name] = config
            for lamella in experiment.positions:
                lamella.task_config[config.task_name] = copy.deepcopy(config)
        # the setup task moves the site; the stack should be taken where it
        # ends up, so the fluorescence pose follows (off by default)
        for configs in [protocol.task_config] + [
            lamella.task_config for lamella in experiment.positions
        ]:
            configs[setup].sync_fluorescence_pose = True
        # after the setup task, before the milling: burn, then image
        tasks.insert(
            1,
            TaskPlan(
                name=SPOT,
                attention=Attention.supervised,
                requires=[setup],
                required=False,
            ),
        )
        # the fluorescence stack after the fiducial, so both are in it
        tasks.insert(3, TaskPlan(name=FMTASK, requires=[fiducial], required=False))
        experiment.save()
        editor = h.window.task_widget
        editor._initialise_widgets()
        editor.workflow_config_changed.emit(protocol.workflow_config)
        h.pump(500)

    # the Protocol tab with each task's settings
    h.show_main_tab("Protocol")
    editor = h.window.task_widget
    editor.task_list_widget.select(SPOT)
    h.pump(600)
    h.shot(
        "protocol-spot-burn",
        callouts=[
            Box(editor.task_list_widget),
            Box(editor.task_editor.parameters),
            editor.pushButton_edit_spot_burn,
        ],
        numbered=True,
    )
    editor.task_list_widget.select(FMTASK)
    h.pump(600)
    h.shot(
        "protocol-acquire-fm",
        callouts=[
            Box(editor.task_list_widget),
            Box(editor.task_editor.fluorescence),
        ],
        numbered=True,
    )

    # -- the run: setup, burn (supervised), fluorescence stack ---------------
    ww = h.window.workflow_tab.lamella_workflow_widget
    ww.lamella_list.set_all_selected(False)
    ww.lamella_list._row(0).checkbox.setChecked(True)
    ww.workflow.set_all_selected(False)
    for i in range(4):
        ww.workflow._row(i).checkbox.setChecked(True)
    h.pump(300)
    h.show_main_tab("Workflow")
    h.shot(
        "workflow-selection",
        callouts=[Box(ww.workflow), h.window.workflow_controls.run_btn],
        numbered=True,
    )
    main_module.confirm_run_workflow_dialog = lambda *_args, **_kwargs: True
    h.ui.run_view.show_summary = lambda: None
    h.window.workflow_controls.run_btn.click()
    h.pump(1500)
    if not h.ui.session.runner.is_running:
        raise RuntimeError("workflow did not start")
    burn_shot_taken = False
    burn_ran = False
    milled = set()
    waited = 0
    while (h.ui.session.runner.is_running or waited < 2000) and waited < 1200000:
        h.pump(250)
        waited += 250
        if h.ui.run_relay.hold is None:
            continue
        h.pump(1200)
        kind, key = _proposal_up(h.ui.proposals)
        if kind == "spot_burn":
            if not burn_shot_taken:
                # the question, on the Experiment tab, and the points on the FIB
                # view with the Spot Burn tab open
                burn_shot_taken = True
                h.show_main_tab("Microscope")
                h.ui.panel.tabWidget.setCurrentWidget(h.ui.panel.experiment_tab)
                h.pump(500)
                h.shot(
                    "prompt-spot-burn",
                    callouts=[
                        Box(h.ui.panel.prompt_bar.message),
                        h.ui.panel.prompt_bar.yes,
                        h.ui.panel.prompt_bar.no,
                    ],
                    numbered=True,
                )
                h.ui.panel.tabWidget.setCurrentWidget(h.ui.panel.spot_burn_widget)
                h.pump(500)
                sbw = h.ui.panel.spot_burn_widget
                fib_panel = h.window.view_controller.widget._all_panels[2]
                h.shot(
                    "spot-burn-tab",
                    callouts=[
                        Box(fib_panel),
                        Box(sbw.coord_editor),
                        sbw.comboBox_beam_current,
                        sbw.doubleSpinBox_exposure_time,
                    ],
                    numbered=True,
                )
            if not burn_ran:
                burn_ran = True
                h.ui.panel.prompt_bar.yes.click()  # Run Spot Burn; re-asks when done
            else:
                h.ui.panel.prompt_bar.no.click()  # Continue
        elif kind == "milling":
            # Run Milling once per task, then Accept when it re-asks
            if key in milled:
                h.ui.panel.prompt_bar.no.click()
            else:
                milled.add(key)
                h.ui.panel.prompt_bar.yes.click()
        else:
            h.ui.panel.prompt_bar.yes.click()
        h.pump(800)
    if h.ui.session.runner.is_running:
        raise RuntimeError("workflow did not finish")
    h.pump(1500)

    # -- a burn by hand: the Spot Burn tab outside a workflow, on the last
    # image the run took -----------------------------------------------------
    from fibsem.imaging.spot import SpotBurnSettings

    h.show_main_tab("Microscope")
    sbw = h.ui.panel.spot_burn_widget
    h.ui.panel.set_spot_burn_widget_active(True)
    h.ui.panel.tabWidget.setCurrentWidget(sbw)
    sbw.set_workflow_mode(False)
    sbw.set_settings(SpotBurnSettings(coordinates=points))
    h.pump(600)
    fib_panel = h.window.view_controller.widget._all_panels[2]
    h.shot(
        "spot-burn-by-hand",
        callouts=[Box(fib_panel), Box(sbw.coord_editor), sbw.pushButton_run_spot_burn],
        numbered=True,
    )
    sbw.clear_points_layer()
    h.pump(300)

    # -- the Lamella tab: the marks in the FIB reference, the FM stack -------
    h.show_main_tab("Lamella")
    led = h.window.lamella_tab.editor
    h.window.lamella_tab.select(lamellae[0])
    h.window.lamella_tab.show_lamella(lamellae[0])
    h.pump(800)
    led.listWidget_selected_task.select(SPOT)
    h.pump(600)
    # the reference taken after the fiducial was milled, at the field the burns
    # were placed at, so the FIB image carries the marks and the fiducial the
    # stack shows too; correlation refuses to seed burns onto another field
    fib_combo = led.combobox_fib_filenames
    finals = [
        i
        for i in range(fib_combo.count())
        if "Mill Fiducial" in str(fib_combo.itemData(i))
        and "final" in str(fib_combo.itemData(i))
    ]
    burn_field = protocol.task_config[SPOT].reference_imaging.field_of_view1
    for i in finals:
        fib_combo.setCurrentIndex(i)
        h.pump(400)
        if abs(float(led.image.metadata.image_settings.hfw) - burn_field) < 1e-9:
            break
    h.pump(800)
    h.shot(
        "lamella-after-burn",
        callouts=[
            Box(led.view_controller.widget),
            fib_combo,
            led.pushButton_open_correlation,
        ],
        numbered=True,
    )
    # the FM image selector shows for a fluorescence task
    led.listWidget_selected_task.select(FMTASK)
    h.pump(800)
    h.shot(
        "lamella-fm-stack",
        callouts=[Box(led.view_controller.widget), led.combobox_fm_filenames],
        numbered=True,
    )
    led.listWidget_selected_task.select(SPOT)
    h.pump(600)

    # -- the correlation dialog, driven through its tabs ----------------------
    def unburnt(milled):
        """The milled regions without the spot burns (the ones with a halo),
        so the fiducial is in both frames of a difference and cancels."""
        return [m for m in milled if not m.halo]

    def fm_marks():
        """Where the burn marks are in the FM frame: the difference between a
        reflection frame with the marks in the scene and one without, at the
        pose and objective position the stack was taken at."""
        microscope = h.ui.microscope
        scene = microscope._connection.sample_scene
        pose = lamellae[0].fluorescence_pose
        microscope.stage_movement.safe_absolute_stage_movement(pose.stage_position)
        fm.objective.insert()
        fm.objective.move_absolute(pose.objective_position)
        fm.set_channel(channels[0])
        with_marks = fm.camera.acquire_image().astype(np.float32)
        kept, scene.milled = scene.milled, unburnt(scene.milled)
        try:
            without = fm.camera.acquire_image().astype(np.float32)
        finally:
            scene.milled = kept
        fm.objective.retract()
        diff = ndi.gaussian_filter(without - with_marks, 1.0)
        # the marks against the frame noise, not against the brightest mark:
        # one under a bright cell differs far more than the others
        centre = float(np.median(diff))
        sigma = 1.4826 * float(np.median(np.abs(diff - centre))) + 1e-6
        labels, n = ndi.label(diff > centre + 8 * sigma)
        if os.environ.get("FIBSEM_GUIDE_DEBUG"):
            from PIL import Image as _Image

            for name, arr in (
                ("with", with_marks),
                ("without", without),
                ("diff", diff),
            ):
                lo, hi = np.percentile(arr, (0.5, 99.5))
                img8 = np.clip((arr - lo) / max(hi - lo, 1e-6) * 255, 0, 255)
                _Image.fromarray(img8.astype(np.uint8)).save(
                    os.path.join(os.environ["FIBSEM_GUIDE_DEBUG"], f"fm-{name}.png")
                )
        found = []
        for k in range(1, n + 1):
            component = labels == k
            if component.sum() < 4:
                continue
            cy, cx = ndi.center_of_mass(component)
            found.append((float(cx), float(cy)))
        return found

    def fib_marks(reference):
        """Where the burn marks are in the FIB reference: the difference
        between a frame with the marks in the scene and one without, at the
        pose and field the reference was taken at."""
        microscope = h.ui.microscope
        scene = microscope._connection.sample_scene
        microscope.stage.move_absolute(lamellae[0].milling_pose.stage_position)
        settings = ImageSettings(
            hfw=float(reference.metadata.image_settings.hfw),
            resolution=tuple(reference.metadata.image_settings.resolution),
            dwell_time=1e-6,
            beam_type=BeamType.ION,
            save=False,
            autocontrast=False,
        )
        with_marks = microscope.imaging.acquire(image_settings=settings).data.astype(
            np.float32
        )
        kept, scene.milled = scene.milled, unburnt(scene.milled)
        try:
            without = microscope.imaging.acquire(image_settings=settings).data.astype(
                np.float32
            )
        finally:
            scene.milled = kept
        # either sign: the 3D sample shows a burn bright in the ion beam
        diff = np.abs(ndi.gaussian_filter(without - with_marks, 1.0))
        centre = float(np.median(diff))
        sigma = 1.4826 * float(np.median(np.abs(diff - centre))) + 1e-6
        labels, n = ndi.label(diff > centre + 8 * sigma)
        found = []
        for k in range(1, n + 1):
            component = labels == k
            if component.sum() < 6:
                continue
            cy, cx = ndi.center_of_mass(component)
            found.append((float(cx), float(cy)))
        if os.environ.get("FIBSEM_GUIDE_DEBUG"):
            from PIL import Image as _Image

            out = os.environ["FIBSEM_GUIDE_DEBUG"]
            for name, arr in (
                ("with", with_marks),
                ("reference", reference.data.astype(np.float32)),
                ("diff", diff),
            ):
                lo, hi = np.percentile(arr, (0.5, 99.5))
                img8 = np.clip((arr - lo) / max(hi - lo, 1e-6) * 255, 0, 255)
                _Image.fromarray(img8.astype(np.uint8)).save(
                    os.path.join(out, f"fib-{name}.png")
                )
            import logging as _logging

            _logging.getLogger(__name__).warning(
                {
                    "msg": "guide_fib_marks",
                    "marks": [(round(x), round(y)) for x, y in found],
                    "reference_hfw": float(reference.metadata.image_settings.hfw),
                    "reference_px": float(reference.metadata.pixel_size.x),
                    "reference_shape": tuple(reference.data.shape),
                    "beam_hfw": float(microscope.ion.hfw.value),
                    "scan_rotation": float(microscope.ion.scan_rotation.value or 0.0),
                    "stage": str(microscope.stage.position.get_value()),
                }
            )
        return found

    def pair(fib_points, candidates):
        """Which FM candidates are the burn marks, in FIB order: the subset
        and order that an affine map from the FIB points fits best. Affine,
        not similarity: the FIB view is foreshortened along one axis."""
        p = np.array(fib_points, dtype=float)
        A = np.hstack([p, np.ones((len(p), 1))])
        best = None
        for combo in itertools.combinations(range(len(candidates)), len(p)):
            for perm in itertools.permutations(combo):
                q = np.array([candidates[k] for k in perm], dtype=float)
                coeff, *_ = np.linalg.lstsq(A, q, rcond=None)
                residual = float(np.abs(A @ coeff - q).sum())
                if best is None or residual < best[0]:
                    best = (residual, [candidates[k] for k in perm])
        return best[1]

    def drive(dialog):
        widget = dialog.widget
        dialog.show()
        h.pump(1200)
        h.shot("correlation-images", target=dialog)
        widget._tabs.setCurrentIndex(1)
        h.pump(400)
        widget._coords_tab.set_channel_selection("Reflection", "GFP")
        fm_image = widget.fm_image if hasattr(widget, "fm_image") else led.fm_image
        # the FIB fiducials are seeded from the burn coordinates; the FM side is
        # picked here, on the marks in the reflection channel at the middle plane
        # The FIB fiducials are seeded from the coordinates the burn was asked
        # for. The burn runs at another current, and the beam shifts with the
        # current (what the milling-current alignment corrects), so the marks
        # land a little off the points. Refine each seed onto its mark in the
        # reference image, as the dialog asks the user to.
        from fibsem.correlation.structures import (
            Coordinate,
            CorrelationInputData,
            PointXYZ,
        )

        fib_list = widget._coords_tab.fib_list
        marks = fib_marks(led.image)
        if len(marks) < len(fib_list.coordinates):
            raise RuntimeError(f"found {len(marks)} burn marks in the FIB reference")
        if os.environ.get("FIBSEM_GUIDE_DEBUG"):
            import logging as _logging

            _logging.getLogger(__name__).warning(
                {
                    "msg": "guide_fib_seeds",
                    "seeds": [
                        (round(c.point.x), round(c.point.y))
                        for c in fib_list.coordinates
                    ],
                    "fib_file": led.combobox_fib_filenames.currentData(),
                }
            )
        # the seeds are normalised to the burn's own image, so on this one they
        # are at another scale: pair them to the marks by the fit, not by distance
        refined = [
            Coordinate(PointXYZ(float(mx), float(my), 0.0), PointType.FIB)
            for mx, my in pair(
                [(c.point.x, c.point.y) for c in fib_list.coordinates], marks
            )
        ]
        data = widget.data
        widget.set_data(
            CorrelationInputData(
                fib_coordinates=refined,
                fib_image=data.fib_image,
                fm_image=data.fm_image,
            )
        )
        widget.data_changed.emit(widget.data)
        seeded = [(c.point.x, c.point.y) for c in refined]
        arr = fm_image.data
        while arr.ndim > 4:
            arr = arr[0]
        z = widget._fm_display.current_z
        candidates = fm_marks()
        if len(candidates) < len(seeded):
            raise RuntimeError(
                f"found {len(candidates)} burn marks in the FM reflection"
            )
        fm_points = pair(seeded, candidates)
        for x, y in fm_points:
            widget._on_canvas_add_requested(x, y, PointType.FM)

        def fm_rects(size=34):
            """Boxes round the burn marks in the FM canvas, in dialog coords:
            matplotlib's display pixels are y-up and at device resolution."""
            canvas = widget._fm_display.canvas
            dpr = canvas.devicePixelRatioF()
            rects = []
            for x, y in fm_points:
                dx, dy = canvas._ax.transData.transform((x, y))
                local = QPoint(int(dx / dpr), int(canvas.height() - dy / dpr))
                centre = canvas.mapTo(dialog, local)
                rects.append(
                    QRect(centre.x() - size // 2, centre.y() - size // 2, size, size)
                )
            return rects

        # the point of interest: the brightest cell in the GFP channel, away
        # from the edges
        gfp = ndi.gaussian_filter(arr[1, z].astype(np.float32), 3)
        margin = gfp.shape[0] // 6
        inner = gfp[margin:-margin, margin:-margin]
        cy, cx = np.unravel_index(np.argmax(inner), inner.shape)
        widget._on_canvas_add_requested(
            float(cx + margin), float(cy + margin), PointType.POI
        )
        h.pump(800)
        h.shot("correlation-coordinates", target=dialog, callout_rects=fm_rects())
        widget._btn_run.click()
        waited = 0
        while widget.result is None and waited < 60000:
            h.pump(250)
            waited += 250
        if widget.result is None:
            raise RuntimeError("correlation did not finish")
        h.pump(800)
        widget._tabs.setCurrentIndex(2)
        h.pump(500)
        h.shot("correlation-results", target=dialog)
        widget._tabs.setCurrentIndex(3)
        h.pump(500)
        h.shot("correlation-refractive-index", target=dialog)
        widget._tabs.setCurrentIndex(2)
        h.pump(300)
        if widget._btn_continue.isEnabled():
            widget._btn_continue.click()
        else:
            dialog.accept()
        h.pump(500)
        return QDialog.DialogCode.Accepted

    original_exec = ctw.CorrelationTabDialog.exec
    original_question = ctw.QMessageBox.question
    ctw.CorrelationTabDialog.exec = drive
    # Continue confirms with a modal Yes/No ("Continue with correlation result
    # and close?"); answered Yes here
    ctw.QMessageBox.question = staticmethod(
        lambda *_a, **_k: ctw.QMessageBox.StandardButton.Yes
    )
    try:
        led.pushButton_open_correlation.click()
        h.pump(1000)
    finally:
        ctw.CorrelationTabDialog.exec = original_exec
        ctw.QMessageBox.question = original_question

    # the accepted point of interest on the Lamella tab, on the reference at
    # the milling task's own field (the larger of the burn task's two)
    led.listWidget_selected_task.select("Rough Milling")
    h.pump(400)
    if finals:
        fib_combo.setCurrentIndex(min(finals))
    h.pump(800)
    h.shot(
        "lamella-after-correlation",
        callouts=[Box(led.view_controller.widget)],
        numbered=True,
    )


# -- entry point --------------------------------------------------------------


def main(argv: Optional[List[str]] = None) -> int:
    # `kill -USR1 <pid>` prints every thread's stack: where a run is stuck
    import faulthandler
    import signal

    faulthandler.register(signal.SIGUSR1, all_threads=True)
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("pages", nargs="*", help="pages to render (default: all)")
    parser.add_argument(
        "--site", type=Path, default=DEFAULT_SITE, help="docs site checkout"
    )
    parser.add_argument(
        "--scale", type=int, choices=(1, 2), default=1, help="output pixel scale"
    )
    parser.add_argument("--list", action="store_true", help="list pages and exit")
    args = parser.parse_args(argv)

    if args.list:
        for name in PAGES:
            print(name)
        return 0
    unknown = [p for p in args.pages if p not in PAGES]
    if unknown:
        parser.error(f"unknown page(s): {', '.join(unknown)}; see --list")
    if not (args.site / "package.json").exists():
        parser.error(f"{args.site} is not the docs site checkout (pass --site)")

    selected = args.pages or list(PAGES)
    harness = Harness(site=args.site, scale=args.scale)
    try:
        for name in selected:
            print(f"{name}:")
            harness.begin_page(name)
            PAGES[name](harness)
        harness.write_manifest()
    finally:
        harness.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
