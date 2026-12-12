"""Holes in the garment that show the bare mannequin."""
from pathlib import Path

import numpy as np
import pytest

from vton.categories import body_mask
from vton.io import load_photo
from vton.quality import MIN_HOLE, checks, flags, missing_garment, old_clothes

MANNEQUIN = Path(__file__).resolve().parents[1] / "assets" / "Mens_Virtual_Try_On_Assets" / "00_mannequin"


@pytest.fixture(scope="module")
def base():
    return np.asarray(load_photo(MANNEQUIN / "men_mannequin.png"))


def legwear(base, cut=None):
    """A layer covering both legs, with an optional (y0, y1, x0, x1) piece cut out."""
    layer = np.zeros(base.shape[:2] + (4,), np.uint8)
    layer[600:1260, 420:700] = (200, 190, 170, 255)
    if cut:
        y0, y1, x0, x1 = cut
        layer[y0:y1, x0:x1, 3] = 0
    return layer


def test_whole_garment_has_no_holes(base):
    assert missing_garment(base, legwear(base)[..., 3]) == 0


def test_hole_over_bare_thigh_is_found_and_flagged(base):
    cut = (880, 930, 455, 505)
    bare = (body_mask(base) > 0) & ~old_clothes(base)
    assert bare[cut[0]:cut[1], cut[2]:cut[3]].mean() > 0.95  # the hole really lies on bare mannequin
    layer = legwear(base, cut)
    assert missing_garment(base, layer[..., 3]) > 2000
    found = checks(base, layer, {}, "trousers")
    assert "missing_garment_px" in flags(found)


def test_thin_slivers_at_edges_are_allowed(base):
    layer = legwear(base, (880, 960, 470, 470 + MIN_HOLE - 4))
    assert missing_garment(base, layer[..., 3]) == 0
