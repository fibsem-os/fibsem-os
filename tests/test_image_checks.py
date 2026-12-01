"""The quality flags on a beam image (`fibsem.analysis.checks`): each measure
in or out against its threshold, with no overall verdict."""

import numpy as np

from fibsem.analysis import checks, measure
from fibsem.analysis.images import Planes


def _scene(blur: int = 0, noise: float = 0.01, seed: int = 0) -> np.ndarray:
    """A 256 px scene of sharp-edged blobs on a mid-grey, blurred by a box of
    *blur* px and with Gaussian *noise* added, on a 16-bit range."""
    rng = np.random.default_rng(seed)
    yy, xx = np.indices((256, 256))
    image = np.full((256, 256), 0.4)
    for _ in range(60):
        cy, cx, r = rng.uniform(0, 256), rng.uniform(0, 256), rng.uniform(2, 10)
        image[(yy - cy) ** 2 + (xx - cx) ** 2 < r**2] = rng.uniform(0.15, 0.85)
    if blur:
        kernel = np.ones(blur) / blur
        image = np.apply_along_axis(np.convolve, 0, image, kernel, "same")
        image = np.apply_along_axis(np.convolve, 1, image, kernel, "same")
    image = image + rng.normal(0, noise, image.shape)
    return (image.clip(0, 1) * 65535).astype(np.uint16)


def test_a_sharp_clean_image_has_nothing_out():
    answer = checks.beam_checks(_scene(), pixel_size=100e-9)
    assert answer["out"] == []
    assert answer["checks"]["detail"]["max_px"] == checks.DETAIL_MAX_PX
    assert answer["checks"]["detail"]["finest_period_m"] < 0.5e-6


def test_a_soft_image_is_out_on_detail_with_its_fix():
    answer = checks.beam_checks(_scene(blur=9), pixel_size=100e-9)
    assert "detail" in answer["out"]
    assert answer["checks"]["detail"]["fix"] == "beam_auto_focus"
    # The same soft image is enough for a job that needs coarser detail.
    coarse = checks.beam_checks(_scene(blur=9), pixel_size=100e-9, need_m=2e-6)
    assert coarse["checks"]["detail"]["in"] is True
    assert coarse["checks"]["detail"]["need_m"] == 2e-6


def test_a_noisy_image_is_out_on_noise():
    answer = checks.beam_checks(_scene(noise=0.15), pixel_size=100e-9)
    assert "noise" in answer["out"]
    assert answer["checks"]["noise"]["range_over_noise"] < checks.NOISE_MIN_RATIO


def test_a_saturated_image_is_out_on_contrast():
    data = _scene()
    data[:, :150] = 65535
    answer = checks.beam_checks(data, pixel_size=100e-9)
    assert "contrast" in answer["out"]
    assert answer["checks"]["contrast"]["problems"]


def test_a_tiny_image_cant_say_its_detail():
    answer = checks.beam_checks(_scene()[:8, :8])
    assert answer["checks"]["detail"]["in"] is None
    assert "detail" not in answer["out"]


def test_the_quality_tool_answers_the_checks_for_a_beam_image_only():
    planes = Planes(_scene()[None, None], ["SEM"])
    planes.pixel_size = 100e-9
    answer = measure.image_quality(planes, need_m=1e-6)
    assert answer["out"] == [] and answer["checks"]["detail"]["need_m"] == 1e-6


def test_the_compact_form_says_each_check_in_one_line():
    answer = checks.beam_checks(_scene(blur=9), pixel_size=100e-9)
    lines = checks.compact(answer)
    assert set(lines) == {"contrast", "detail", "noise"}
    assert lines["contrast"] == "in"
    assert (
        lines["detail"].startswith("out: ")
        and "fix: beam_auto_focus" in lines["detail"]
    )


def test_a_check_it_cannot_measure_is_unknown_not_a_pass():
    flat = np.full((256, 256), 30000, dtype=np.uint16)
    answer = checks.beam_checks(flat, pixel_size=100e-9)
    assert answer["unknown"], answer
    assert not set(answer["unknown"]) & set(answer["out"])
