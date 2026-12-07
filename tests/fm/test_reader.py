"""Reading a fluorescence image from other software for import.

The reader must keep the pixels as stored and suggest only what the file actually
says: which axis is what, a pixel size in a physical unit (never a print resolution),
channel names and colours. The builder must then turn confirmed answers into an image
that saves and loads back as it was built. No Qt, no network.
"""

import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import tifffile
from PIL import Image

from fibsem.fm.reader import (
    ImportSource,
    _ome_colours,
    arrange,
    build_image,
    check_roles,
    default_channels,
    nearest_colour,
    read_source,
    suggest_roles,
)
from fibsem.fm.structures import (
    FluorescenceChannelMetadata,
    FluorescenceImage,
    FluorescenceImageMetadata,
)
from fibsem.structures.settings import FibsemStagePosition
from fibsem.structures.system import CameraImageTransform

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")


def planes(nc, nz, h=6, w=7):
    data = np.zeros((nc, nz, h, w), dtype=np.uint16)
    for c in range(nc):
        for z in range(nz):
            data[c, z] = (10 * c + z + 1) * 97 + np.arange(h * w).reshape(h, w) % 3
    return data


# ── roles ─────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "axes, roles",
    [
        ("YX", "YX"),
        ("ZYX", "ZYX"),
        ("CZYX", "CZYX"),
        ("ZCYX", "ZCYX"),  # ImageJ: kept as stored, arranged later
        ("IYX", "ZYX"),  # a page sequence is z, as the loader has it
        ("QQYX", "CZYX"),
        ("YXS", "YXC"),  # colour samples are channels
        ("IYXS", "ZYXC"),
        ("CYXS", "CYXZ"),  # channels named too: the samples take a free role
        ("TZCYX", "TZCYX"),
        ("QQQYX", "CZTYX"),  # one unnamed axis too many becomes time
    ],
)
def test_roles_are_suggested_from_what_the_file_says(axes, roles):
    assert suggest_roles(axes) == roles


@pytest.mark.parametrize(
    "roles, shape, message",
    [
        ("CZY", (2, 3, 4, 5), "4 axes"),
        ("CCYX", (2, 3, 4, 5), "only one axis can be Channel"),
        ("CZYY", (2, 3, 4, 5), "exactly one axis must be Y"),
        ("CZ?X", (2, 3, 4, 5), "is not a role"),
    ],
)
def test_roles_that_cannot_be_used_say_why(roles, shape, message):
    with pytest.raises(ValueError, match=message):
        check_roles(roles, shape)


def test_arranging_follows_the_roles_given_not_the_file():
    """The user corrects a file: what was read as z is channels, and back."""
    data = planes(2, 3)  # stored C, Z
    np.testing.assert_array_equal(arrange(data, "CZYX"), data)
    np.testing.assert_array_equal(arrange(data, "ZCYX"), data.transpose(1, 0, 2, 3))
    stored = np.stack([data, data + 1])  # T, C, Z
    np.testing.assert_array_equal(arrange(stored, "TCZYX"), data)  # first point


# ── reading ───────────────────────────────────────────────────────────────────


def test_a_plain_stack_is_z_with_no_pixel_size(tmp_path):
    path = str(tmp_path / "plain.tif")
    tifffile.imwrite(path, planes(1, 5)[0], photometric="minisblack")

    source = read_source(path)

    assert source.roles == "ZYX"
    assert source.pixel_size is None
    assert (source.channel_names, source.channel_colors) == (["Channel-01"], ["gray"])
    assert source.described_by == "no metadata"


def test_a_resolution_in_inches_is_not_a_pixel_size(tmp_path):
    """Zeiss exports say 300 dpi: a print setting."""
    path = str(tmp_path / "export.tif")
    tifffile.imwrite(path, planes(1, 1)[0, 0], resolution=(300, 300), resolutionunit=2)
    assert read_source(path).pixel_size is None


def test_a_resolution_in_centimetres_is_read(tmp_path):
    path = str(tmp_path / "cm.tif")
    per_cm = 1 / 1.3e-5  # 0.13 um pixels, as a METEOR export states them
    tifffile.imwrite(
        path, planes(1, 1)[0, 0], resolution=(per_cm, per_cm), resolutionunit=3
    )
    assert read_source(path).pixel_size == pytest.approx(0.13e-6)


def test_an_implausible_pixel_size_is_not_suggested(tmp_path):
    path = str(tmp_path / "odd.tif")
    tifffile.imwrite(path, planes(1, 1)[0, 0], resolution=(1, 1), resolutionunit=3)
    assert read_source(path).pixel_size is None  # 1 cm pixels


@pytest.mark.parametrize(
    "unit, per_unit, expected",
    [("micron", 1 / 0.325, 0.325e-6), ("nm", 1 / 130, 130e-9)],
)
def test_an_imagej_hyperstack_gives_its_axes_and_pixel_size(
    tmp_path, unit, per_unit, expected
):
    data = planes(3, 4)
    path = str(tmp_path / "stack.ij.tiff")
    tifffile.imwrite(
        path,
        data.transpose(1, 0, 2, 3),
        imagej=True,
        resolution=(per_unit, per_unit),
        metadata={"axes": "ZCYX", "unit": unit},
    )

    source = read_source(path)

    assert source.axes == "ZCYX" and source.roles == "ZCYX"
    assert source.described_by == "ImageJ metadata"
    assert source.pixel_size == pytest.approx(expected)
    assert source.channel_names == ["Channel-01", "Channel-02", "Channel-03"]
    np.testing.assert_array_equal(arrange(source.data, source.roles), data)


def test_an_ome_tiff_from_other_software_gives_its_names_and_pixel_size(tmp_path):
    path = str(tmp_path / "foreign.ome.tif")
    tifffile.imwrite(
        path,
        planes(2, 3),
        ome=True,
        photometric="minisblack",
        metadata={
            "axes": "CZYX",
            "PhysicalSizeX": 0.2,
            "PhysicalSizeY": 0.2,
            "Channel": {"Name": ["DAPI", "GFP"]},
        },
    )

    source = read_source(path)

    assert source.described_by == "OME metadata"
    assert source.pixel_size == pytest.approx(0.2e-6)
    assert source.channel_names == ["DAPI", "GFP"]
    assert source.roles == "CZYX"


def test_our_own_file_gives_its_channels_and_colours(tmp_path):
    """A FibsemOS image missing only its placement, say one taken before geometry
    was recorded, keeps what it knows."""
    data = planes(2, 1)
    metadata = FluorescenceImageMetadata(
        acquisition_datetime="2026-09-23T10:00:00",
        pixel_size_x=1.1e-7,
        pixel_size_y=1.1e-7,
        channels=[
            FluorescenceChannelMetadata(
                name=n,
                excitation_wavelength=wl,
                power=0.5,
                exposure_time=0.2,
                gain=1.0,
                offset=0.0,
                color=c,
            )
            for n, wl, c in (("GFP", 488.0, "green"), ("mCherry", 561.0, "red"))
        ],
    )
    path = str(tmp_path / "ours.ome.tiff")
    FluorescenceImage(data=data, metadata=metadata).save(path)

    source = read_source(path)

    assert source.described_by == "FibsemOS metadata"
    assert (source.channel_names, source.channel_colors) == (
        ["GFP", "mCherry"],
        ["green", "red"],
    )
    assert source.pixel_size == pytest.approx(1.1e-7)
    assert [c.excitation_wavelength for c in source.channel_metadata] == [488.0, 561.0]


def test_an_rgb_tiff_is_red_green_and_blue(tmp_path):
    rgb = np.zeros((6, 7, 3), dtype=np.uint8)
    rgb[..., 1] = 200
    path = str(tmp_path / "export.tif")
    tifffile.imwrite(path, rgb, photometric="rgb")

    source = read_source(path)

    assert source.is_rgb and source.roles == "YXC"
    assert list(zip(source.channel_names, source.channel_colors)) == [
        ("Red", "red"),
        ("Green", "green"),
        ("Blue", "blue"),
    ]
    arranged = arrange(source.data, source.roles)
    assert arranged.shape == (3, 1, 6, 7)
    assert arranged[1].max() == 200 and arranged[0].max() == 0


@pytest.mark.parametrize("suffix", [".png", ".jpg"])
def test_a_png_or_jpeg_screenshot_is_read_as_rgb(tmp_path, suffix):
    rgb = np.zeros((10, 12, 3), dtype=np.uint8)
    rgb[..., 0] = 250
    path = str(tmp_path / f"shot{suffix}")
    Image.fromarray(rgb).save(path)

    source = read_source(path)

    assert source.axes == "YXS" and source.roles == "YXC"
    assert source.pixel_size is None
    assert source.data.shape == (10, 12, 3)
    assert source.data[..., 0].min() > 240  # JPEG is lossy; red is still red


def test_a_16_bit_grey_png_keeps_its_depth(tmp_path):
    grey = (np.arange(10 * 12).reshape(10, 12) * 500).astype(np.uint16)
    path = str(tmp_path / "grey.png")
    Image.fromarray(grey).save(path)

    source = read_source(path)

    assert source.roles == "YX"
    np.testing.assert_array_equal(source.data, grey)


def test_other_files_are_refused(tmp_path):
    path = tmp_path / "image.nd2"
    path.write_bytes(b"ND2")
    with pytest.raises(ValueError, match="can import"):
        read_source(str(path))


# ── Zeiss CZI ─────────────────────────────────────────────────────────────────
# czifile cannot write a CZI and a real one is megabytes, so these stand a module
# in for czifile that hands back pixels and the XML ZEN writes.


def _czi_channel(name="EGFP", lasers=(488,), colour="#FF00FF5B"):
    lit = "".join(
        f"<LightSourceSettings><Wavelength>{w}</Wavelength></LightSourceSettings>"
        for w in lasers
    )
    return (
        f'<Channel Id="Channel:0" Name="{name}">'
        "<ExcitationWavelength>488</ExcitationWavelength>"
        "<EmissionWavelength>509</EmissionWavelength>"
        f"<Color>{colour}</Color>"
        "<DetectionWavelength><Ranges>465-649</Ranges></DetectionWavelength>"
        f"<LightSourcesSettings>{lit}</LightSourcesSettings></Channel>"
    )


def _czi_xml(*channels, pixel_size="1.2478515625E-06"):
    return (
        "<ImageDocument><Metadata>"
        "<Scaling><Items>"
        f'<Distance Id="X"><Value>{pixel_size}</Value></Distance>'
        f'<Distance Id="Y"><Value>{pixel_size}</Value></Distance>'
        "</Items></Scaling>"
        "<Information><Image><Dimensions><Channels>"
        + "".join(channels)
        + "</Channels></Dimensions></Image></Information>"
        "</Metadata></ImageDocument>"
    )


def _czifile(monkeypatch, data, dims, xml, scenes=1):
    image = SimpleNamespace(dims=tuple(dims), asarray=lambda fillvalue=0: data)

    class CziFile:
        def __init__(self, path):
            self.scenes = {i: image for i in range(scenes)}

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def metadata(self):
            return xml

    module = ModuleType("czifile")
    module.CziFile = CziFile
    monkeypatch.setitem(sys.modules, "czifile", module)


def test_a_czi_states_its_pixel_size_and_channel(tmp_path, monkeypatch):
    data = np.arange(5 * 6 * 7, dtype=np.uint8).reshape(5, 6, 7)
    _czifile(monkeypatch, data, "ZYX", _czi_xml(_czi_channel()))

    source = read_source(str(tmp_path / "stack.czi"))

    assert source.axes == "ZYX" and source.roles == "ZYX"
    np.testing.assert_array_equal(source.data, data)
    assert source.pixel_size == pytest.approx(1.2478515625e-06)
    assert source.channel_names == ["EGFP"]
    assert source.channel_colors == ["green"]
    assert source.described_by == "CZI metadata"
    assert source.from_other_microscope
    (channel,) = source.channel_metadata
    assert channel.excitation_wavelength == 488


def test_a_czi_channel_lit_by_one_laser_is_excited_by_it(tmp_path, monkeypatch):
    """ZEN keeps the dye template's 488 nm on a channel imaged with the 405 laser."""
    xml = _czi_xml(_czi_channel(lasers=(405,)))
    _czifile(monkeypatch, np.zeros((4, 4), np.uint8), "YX", xml)

    (channel,) = read_source(str(tmp_path / "a.czi")).channel_metadata

    assert channel.excitation_wavelength == 405


def test_a_czi_channel_lit_by_several_lasers_keeps_its_stated_excitation(
    tmp_path, monkeypatch
):
    xml = _czi_xml(_czi_channel(lasers=(405, 488, 561)))
    _czifile(monkeypatch, np.zeros((4, 4), np.uint8), "YX", xml)

    (channel,) = read_source(str(tmp_path / "a.czi")).channel_metadata

    assert channel.excitation_wavelength == 488


def test_czi_channels_name_their_axis(tmp_path, monkeypatch):
    data = np.zeros((2, 3, 4, 5), np.uint16)
    xml = _czi_xml(
        _czi_channel("DAPI", (405,), "#FF0000FF"),
        _czi_channel("mCherry", (561,), "#FFFF0000"),
    )
    _czifile(monkeypatch, data, "CZYX", xml)

    source = read_source(str(tmp_path / "two.czi"))
    image = build_image(
        source,
        source.roles,
        source.pixel_size,
        source.channel_names,
        source.channel_colors,
    )

    assert source.channel_names == ["DAPI", "mCherry"]
    assert source.channel_colors == ["blue", "red"]
    assert image.data.shape == (2, 3, 4, 5)
    assert [c.excitation_wavelength for c in image.metadata.channels] == [405, 561]


def test_a_czi_without_metadata_still_reads(tmp_path, monkeypatch):
    _czifile(monkeypatch, np.zeros((4, 4), np.uint8), "YX", "not xml")

    source = read_source(str(tmp_path / "bare.czi"))

    assert source.pixel_size is None
    assert source.channel_names == ["Channel-01"]


def test_czifile_for_python_3_11_gives_the_first_scene(tmp_path, monkeypatch):
    """czifile 2019.7.2.3 has no scenes: one array with every axis, scenes as S and
    colour samples as 0."""
    data = np.arange(2 * 1 * 3 * 4 * 5, dtype=np.uint8).reshape(2, 1, 3, 4, 5, 1)

    class CziFile:
        axes = "STZYX0"

        def __init__(self, path):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def asarray(self):
            return data

        def metadata(self):
            return _czi_xml(_czi_channel())

    module = ModuleType("czifile")
    module.CziFile = CziFile
    monkeypatch.setitem(sys.modules, "czifile", module)

    source = read_source(str(tmp_path / "old.czi"))

    assert source.axes == "ZYX"
    np.testing.assert_array_equal(source.data, data[0, 0, ..., 0])
    assert source.channel_names == ["EGFP"]


def test_a_czi_without_czifile_says_how_to_read_it(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "czifile", None)

    with pytest.raises(ValueError, match="czi"):
        read_source(str(tmp_path / "image.czi"))


# ── colours ───────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "colour, expected",
    [("#04ff00", "green"), ("#ff1800", "red"), ("#ffffff", "gray"), ("cyan", "cyan")],
)
def test_a_files_colour_becomes_the_nearest_fm_colour(colour, expected):
    assert nearest_colour(colour) == expected


def _ome(*rgbs):
    channels = [
        SimpleNamespace(color=SimpleNamespace(as_rgb_tuple=lambda rgb=rgb: rgb))
        for rgb in rgbs
    ]
    return SimpleNamespace(
        images=[SimpleNamespace(pixels=SimpleNamespace(channels=channels))]
    )


def test_white_is_kept_beside_real_colours_but_all_white_says_nothing():
    """A METEOR reflection channel is white among coloured ones; OME's default is
    white for every channel."""
    assert _ome_colours(_ome((255, 0, 0), (255, 255, 255))) == ["#ff0000", "#ffffff"]
    assert _ome_colours(_ome((255, 255, 255), (255, 255, 255))) == [None, None]


def test_default_channels_are_grey_alone_and_coloured_together():
    assert default_channels(1) == (["Channel-01"], ["gray"])
    names, colours = default_channels(3)
    assert names == ["Channel-01", "Channel-02", "Channel-03"]
    assert len(set(colours)) == 3


# ── building ──────────────────────────────────────────────────────────────────


def _source(data, axes, **kw):
    return ImportSource(
        path="/data/import.tif", data=data, axes=axes, roles=suggest_roles(axes), **kw
    )


def test_the_built_image_has_the_confirmed_axes_pixel_size_and_channels():
    stored = planes(2, 3).transpose(1, 0, 2, 3)  # read as ZCYX
    geometry = SimpleNamespace(kind="stand-in")
    base = FibsemStagePosition(x=1e-4, y=-2e-4, z=0.0, r=0.0, t=0.0)

    image = build_image(
        _source(stored, "ZCYX"),
        "ZCYX",
        pixel_size=0.325e-6,
        channel_names=["GFP", "RFP"],
        channel_colors=["green", "red"],
        geometry=geometry,
        stage_position=base,
    )

    np.testing.assert_array_equal(image.data, planes(2, 3))
    md = image.metadata
    assert md.pixel_size_x == md.pixel_size_y == pytest.approx(0.325e-6)
    assert [(c.name, c.color) for c in md.channels] == [
        ("GFP", "green"),
        ("RFP", "red"),
    ]
    assert md.geometry is geometry and md.stage_position is base
    assert md.resolution == (7, 6)
    assert "import.tif" in md.description


def test_a_flip_mirrors_left_to_right_only():
    data = planes(1, 1)
    image = build_image(
        _source(data[0, 0], "YX"), "YX", 1e-6, ["c"], ["gray"], flip=True
    )
    np.testing.assert_array_equal(image.data, data[..., ::-1])
    assert "mirrored" in image.metadata.description


def test_the_files_own_channel_records_are_kept():
    known = [
        FluorescenceChannelMetadata(
            name="EGFP",
            excitation_wavelength=470.0,
            power=0.2,
            exposure_time=0.05,
            gain=1.1,
            offset=0.0,
        )
    ]
    image = build_image(
        _source(planes(1, 2), "CZYX", channel_metadata=known),
        "CZYX",
        1e-7,
        ["GFP (renamed)"],
        ["green"],
    )
    channel = image.metadata.channels[0]
    assert (channel.name, channel.color) == ("GFP (renamed)", "green")
    assert (channel.excitation_wavelength, channel.exposure_time) == (470.0, 0.05)


@pytest.mark.parametrize(
    "names, pixel_size, message",
    [(["one"], 1e-6, "2 channels need"), (["a", "b"], 0.0, "pixel size")],
)
def test_building_refuses_what_it_cannot_place(names, pixel_size, message):
    with pytest.raises(ValueError, match=message):
        build_image(
            _source(planes(2, 1), "CZYX"),
            "CZYX",
            pixel_size,
            names,
            ["gray"] * len(names),
        )


def test_the_built_image_saves_and_loads_back_as_built(tmp_path):
    """What goes into the grid folder is our own OME-TIFF: it must come back with
    its pixels, channels, pixel size and placement intact."""
    from fibsem.structures.system import FibsemHardwareGeometry

    geometry = FibsemHardwareGeometry(
        column_tilt=52.0,
        fib_column_tilt=52.0,
        shuttle_pre_tilt=0.0,
        rotation_reference=0.0,
        rotation_180=180.0,
        fm_is_pose=True,
        mirrors_back_view=True,
        camera_tilt=0.0,
        transform=CameraImageTransform.NONE,
    )
    base = FibsemStagePosition(x=1e-4, y=-2e-4, z=0.0, r=0.0, t=0.0)
    image = build_image(
        _source(planes(3, 2).transpose(1, 0, 2, 3), "ZCYX"),
        "ZCYX",
        0.13e-6,
        ["Reflection", "EGFP", "RFP"],
        ["gray", "green", "red"],
        flip=True,
        geometry=geometry,
        stage_position=base,
    )
    path = str(tmp_path / "imported.ome.tiff")
    image.save(path)
    with tifffile.TiffFile(path) as tif:
        page = tif.pages.first
        assert page.compression.name == "ADOBE_DEFLATE"
        assert tifffile.PREDICTOR(page.predictor).name == "HORIZONTAL"

    back = FluorescenceImage.load(path)

    np.testing.assert_array_equal(back.data, image.data)
    assert [(c.name, c.color) for c in back.metadata.channels] == [
        ("Reflection", "gray"),
        ("EGFP", "green"),
        ("RFP", "red"),
    ]
    assert back.metadata.pixel_size_x == pytest.approx(0.13e-6)
    assert back.metadata.geometry == geometry
    assert (back.metadata.stage_position.x, back.metadata.stage_position.y) == (
        pytest.approx(1e-4),
        pytest.approx(-2e-4),
    )


# ── how an imported image is assumed to have been taken ────────────────────────


class _NoFM:
    """A FIB/SEM with no fluorescence microscope: the case a truly external image is."""

    def __init__(self):
        from fibsem.structures.system import FibsemHardwareGeometry

        self.geometry = FibsemHardwareGeometry(
            column_tilt=52.0,
            fib_column_tilt=52.0,
            shuttle_pre_tilt=35.0,
            rotation_reference=0.0,
            rotation_180=180.0,
            fm_is_pose=False,
            mirrors_back_view=False,
            camera_tilt=12.0,
            transform=CameraImageTransform.FLIP_XY,
        )

    def fm_image_geometry(self):
        raise ValueError("Fluorescence microscope is not available.")

    def hardware_geometry(self):
        return self.geometry

    @property
    def stage_movement(self):
        return self

    def orientation(self, name):
        if name == "FM":
            raise ValueError(f"Orientation {name} not supported.")
        return FibsemStagePosition(r=0.1, t=0.2)


def test_without_an_fm_the_image_is_taken_as_seen_straight_down():
    from fibsem.fm.reader import assumed_geometry, assumed_pose

    scope = _NoFM()
    geometry = assumed_geometry(scope)
    assert geometry.transform == CameraImageTransform.NONE
    assert geometry.camera_tilt == 0.0
    assert geometry.shuttle_pre_tilt == 35.0  # the instrument's own terms kept
    pose = assumed_pose(scope)
    assert (pose.r, pose.t) == (0.1, 0.2)  # the SEM's


def test_a_meteor_imagej_export_reads_without_an_error_in_the_log(tmp_path, caplog):
    """The METEOR `.ij.tiff` carries OME text tifffile cannot parse; read as
    ImageJ, its axes come through and nothing is logged as an error."""
    import logging

    data = planes(2, 3)  # C, Z
    description = (
        "ImageJ=1.11a\nimages=6\nchannels=2\nslices=3\nframes=1\nhyperstack=true\n"
        'unit=micron\n<?xml version="1.0"?><OME xmlns="http://www.openmicroscopy.org/'
        'Schemas/OME/2016-06"><Image ID="Image:0"><Pixels ID="Pixels:0" '
        'DimensionOrder="XYZTC" Type="uint16" SizeX="7" SizeY="6" SizeZ="3" SizeC="2" '
        'SizeT="1"/></Image></OME>\n'
    )
    path = str(tmp_path / "feature.ij.tiff")
    with tifffile.TiffWriter(path) as writer:
        for z in range(3):
            for c in range(2):
                writer.write(
                    data[c, z],
                    photometric="minisblack",
                    description=description if (z, c) == (0, 0) else None,
                    metadata=None,
                    contiguous=False,
                )

    with caplog.at_level(logging.ERROR, logger="tifffile"):
        source = read_source(path)

    assert source.axes == "ZCYX" and source.described_by == "ImageJ metadata"
    np.testing.assert_array_equal(arrange(source.data, source.roles), data)
    assert [r.getMessage() for r in caplog.records if r.name == "tifffile"] == []


def test_an_imported_image_records_no_acquisition_time(tmp_path):
    """A file's modification time is all an import knows; it is not the
    acquisition's, so `acquisition_datetime` stays unset."""
    path = tmp_path / "import.tif"
    tifffile.imwrite(path, planes(1, 2)[0])
    source = ImportSource(path=str(path), data=planes(1, 2)[0], axes="ZYX", roles="ZYX")

    image = build_image(
        source,
        "ZYX",
        pixel_size=1e-7,
        channel_names=["GFP"],
        channel_colors=["green"],
        geometry=None,
        stage_position=None,
    )

    md = image.metadata
    assert md.acquisition_datetime is None


def test_an_ome_tiff_with_no_wavelengths_imports_and_saves(tmp_path):
    """Another program's OME may leave out the excitation wavelength. The import keeps
    the file's channel records, so the copy saved has none either, rather than a 0 nm
    that OME refuses."""
    path = str(tmp_path / "foreign.ome.tif")
    tifffile.imwrite(
        path,
        planes(2, 1),
        ome=True,
        photometric="minisblack",
        metadata={
            "axes": "CZYX",
            "PhysicalSizeX": 0.1,
            "PhysicalSizeY": 0.1,
            "Channel": {"Name": ["Reflection", "EGFP"]},
        },
    )
    source = read_source(path)
    image = build_image(
        source, source.roles, source.pixel_size, source.channel_names, ["gray", "green"]
    )

    copy = FluorescenceImage.load(image.save(str(tmp_path / "copy.ome.tiff")))

    assert [c.name for c in copy.metadata.channels] == ["Reflection", "EGFP"]
