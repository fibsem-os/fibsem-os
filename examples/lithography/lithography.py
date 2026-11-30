import os

import numpy as np
from PIL import Image

from fibsem import utils
from fibsem.structures.settings import FibsemBitmapSettings, FibsemMillingSettings

BASE_PATH = os.path.dirname(__file__)


def save_profile_to_bmp(arr: np.ndarray, fname: str = "profile.bmp"):

    # scale values to int
    arr = (arr / np.max(arr)) * 255
    arr = arr.astype(np.uint8)

    # save profile
    Image.fromarray(arr).convert("RGB").save(fname)


def main():

    PROTOCOL_PATH = os.path.join(BASE_PATH, "protocol.yaml")
    microscope, settings = utils.setup_session(protocol_path=PROTOCOL_PATH)

    # move to the milling angle
    microscope.stage_movement.move_to_orientation("FIB")

    # lens profile files
    npy_path = os.path.join(BASE_PATH, settings.protocol["profile"])
    bmp_path = os.path.join(BASE_PATH, "profile.bmp")

    # load milling properties
    profile = np.load(npy_path)
    lens_height = settings.protocol["milling"]["height"]
    lens_width = settings.protocol["milling"]["width"]

    # save profile to bmp
    save_profile_to_bmp(profile, bmp_path)

    # milling setup
    microscope.milling.setup(
        FibsemMillingSettings(
            milling_current=settings.protocol["milling"]["milling_current"],
            application_file=settings.protocol["application_file"],
        )
    )

    # surface milling, then the lens itself, from the same bitmap
    for depth in (
        settings.protocol["milling"]["initial_depth"],
        settings.protocol["milling"]["milling_depth"],
    ):
        microscope.milling.draw(
            [
                FibsemBitmapSettings(
                    width=lens_width,
                    height=lens_height,
                    depth=depth,
                    centre_x=0,
                    centre_y=0,
                    path=bmp_path,
                )
            ]
        )
    microscope.milling.run()
    microscope.milling.finish()


if __name__ == "__main__":
    main()
