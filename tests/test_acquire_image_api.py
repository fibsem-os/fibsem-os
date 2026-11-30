from __future__ import annotations

import pytest

from fibsem import utils
from fibsem.microscope import FibsemMicroscope, MovedWarning
from fibsem.structures.image import FibsemImage
from fibsem.structures.settings import BeamType, ImageSettings
from fibsem.structures.system import MicroscopeSettings


@pytest.fixture
def demo_microscope() -> tuple[FibsemMicroscope, MicroscopeSettings]:
    """Fixture that provides a demo microscope and settings for testing."""
    microscope, settings = utils.setup_session(manufacturer="Demo")
    return microscope, settings


def test_parameter_validation(demo_microscope):
    """Test parameter validation for the new acquire_image API."""
    microscope, settings = demo_microscope

    # Should raise ValueError when neither parameter provided
    with pytest.raises(
        ValueError, match="Must provide either image_settings.*or beam_type"
    ):
        with pytest.warns(MovedWarning):
            microscope.acquire_image()

    # Should work with only image_settings
    image = microscope.imaging.acquire(image_settings=settings.image)
    assert isinstance(image, FibsemImage)
    assert image is not None

    # Should work with only beam_type
    image = microscope.imaging.acquire(BeamType.ELECTRON)
    assert isinstance(image, FibsemImage)
    assert image is not None

    # Should work with both parameters (image_settings takes precedence)
    image = microscope.imaging.acquire(BeamType.ION, image_settings=settings.image)
    assert isinstance(image, FibsemImage)
    assert image is not None


def test_image_settings_precedence(demo_microscope):
    """Test that image_settings takes precedence when both parameters are provided."""
    microscope, settings = demo_microscope

    electron_settings = ImageSettings(
        beam_type=BeamType.ELECTRON, hfw=1e-6, resolution=(1024, 1024), dwell_time=1e-6
    )

    # Provide both image_settings (ELECTRON) and beam_type (ION)
    # image_settings should take precedence
    image = microscope.imaging.acquire(BeamType.ION, image_settings=electron_settings)

    # Verify image_settings took precedence over beam_type parameter
    assert image.metadata.image_settings.beam_type == BeamType.ELECTRON
    assert image.metadata.image_settings.hfw == 1e-6
    assert image.metadata.image_settings.resolution == (1024, 1024)
    assert image.metadata.image_settings.dwell_time == 1e-6


def test_current_settings_usage(demo_microscope):
    """Test that beam_type parameter uses current microscope settings."""
    microscope, settings = demo_microscope

    # Set up some specific current settings for ELECTRON beam
    test_hfw = 50e-6
    microscope.electron.hfw.value = test_hfw

    # Acquire with beam_type only - should use current microscope settings
    image: FibsemImage = microscope.imaging.acquire(BeamType.ELECTRON)

    current_settings = microscope.electron.image_settings()

    # Should use current microscope settings
    assert image.metadata.image_settings.beam_type == BeamType.ELECTRON
    assert image.metadata.image_settings.hfw == current_settings.hfw
    assert (
        abs(image.metadata.image_settings.hfw - test_hfw) < 1e-9
    )  # Should be close to what we set

    test_hfw_ion = 100e-6
    microscope.ion.hfw.value = test_hfw_ion

    image_ion: FibsemImage = microscope.imaging.acquire(BeamType.ION)
    current_settings_ion = microscope.ion.image_settings()

    assert image_ion.metadata.image_settings.beam_type == BeamType.ION
    assert image_ion.metadata.image_settings.hfw == current_settings_ion.hfw
    assert abs(image_ion.metadata.image_settings.hfw - test_hfw_ion) < 1e-9


def test_metadata_consistency(demo_microscope):
    """Test that metadata is correctly set for both calling patterns."""
    microscope, settings = demo_microscope

    image1 = microscope.imaging.acquire(image_settings=settings.image)
    assert image1.metadata.user == microscope.user
    assert image1.metadata.experiment == microscope.experiment
    assert image1.metadata.system_info == microscope.system.info
    assert image1.metadata.hardware_geometry == microscope.hardware_geometry()
    assert image1.metadata.image_settings is not None
    assert image1.metadata.microscope_state is not None

    image2 = microscope.imaging.acquire(BeamType.ELECTRON)
    assert image2.metadata.user == microscope.user
    assert image2.metadata.experiment == microscope.experiment
    assert image2.metadata.system_info == microscope.system.info
    assert image2.metadata.hardware_geometry == microscope.hardware_geometry()
    assert image2.metadata.image_settings is not None
    assert image2.metadata.microscope_state is not None

    # Both should have valid metadata structure
    assert hasattr(image1.metadata, "image_settings")
    assert hasattr(image2.metadata, "image_settings")
