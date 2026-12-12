"""Smudged fabric poking into the neck opening of a top."""
from pathlib import Path

import cv2
import numpy as np
import pytest

from vton.io import load_photo
from vton.quality import LIMITS, checks, flags, neck_slivers, penalty

MANNEQUIN = Path(__file__).resolve().parents[1] / "assets" / "Mens_Virtual_Try_On_Assets" / "00_mannequin"


@pytest.fixture(scope="module")
def base():
    return np.asarray(load_photo(MANNEQUIN / "men_mannequin.png"))


def top(base, hook=False):
    """A top with a smooth V opening at the neck, and optionally a thin smeared hook poking into it."""
    layer = np.zeros(base.shape[:2] + (4,), np.uint8)
    layer[180:800, 300:820] = (120, 150, 110, 255)
    cv2.fillPoly(layer, [np.array([(500, 180), (620, 180), (560, 330)], np.int32)], (0, 0, 0, 0))
    if hook:
        layer[230:236, 505:545] = (120, 150, 110, 255)
    return layer


def test_smooth_opening_is_clean(base):
    assert neck_slivers(base, top(base)[..., 3], "half_zip") == 0


def test_smeared_hook_is_flagged(base):
    layer = top(base, hook=True)
    assert neck_slivers(base, layer[..., 3], "half_zip") > LIMITS["neck_sliver_px"][0]
    found = checks(base, layer, {}, "half_zip")
    assert "neck_sliver_px" in flags(found)


def test_only_tops_are_checked(base):
    assert neck_slivers(base, top(base, hook=True)[..., 3], "shorts") == 0


def test_a_clean_neck_does_not_change_the_ranking(base):
    found = checks(base, top(base), {}, "polo")
    without = {k: v for k, v in found.items() if k != "neck_sliver_px"}
    assert penalty(found) == penalty(without)
