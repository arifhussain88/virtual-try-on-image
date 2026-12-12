import numpy as np
import pytest
from PIL import Image, ImageDraw

pytest.importorskip("pymatting")
from vton.categories import BASE_SIZE, CATEGORIES, LOWER, body_mask, edit_mask, guide_image, model_inputs
from vton.colour import match_colour, product_mask
from vton.cutout import add_accessories, complete_shape, to_lab
from vton.finish import cover_gaps, drop_background_specks, finish, side_gaps
from vton.io import load_photo
from tests.test_core import BASE

PRODUCTS = sorted((BASE.parents[1] / "products").glob("*/*.png"))


@pytest.fixture(scope="module")
def base():
    return np.asarray(load_photo(BASE))


def painted(base, colour, left=430, right=690):
    """A fake render: a plain garment on the torso."""
    image, _ = model_inputs(base, "polo")
    x0, y0, x1, _ = CATEGORIES["polo"].crop
    k = image.width / (x1 - x0)
    m = Image.new("L", image.size)
    ImageDraw.Draw(m).rectangle([(left - x0) * k, (300 - y0) * k, (right - x0) * k, (680 - y0) * k], fill=255)
    m = np.asarray(m) > 0
    render = np.asarray(image).copy()
    render[m] = colour
    return render, m


def test_finish_gives_matching_native_outputs(base):
    render, mask = painted(base, (90, 60, 60))
    photo = np.full((600, 600, 3), 230, np.uint8)
    photo[150:450, 150:450] = (110, 20, 40)
    mannequin, layer, report = finish(base, render, mask, photo, "polo")
    assert (layer.shape[1], layer.shape[0]) == BASE_SIZE and layer.shape[2] == 4
    assert report["size_matches"] and report["opaque_mismatch_px"] == 0 and report["overlay_max_diff"] == 0
    assert report["colour_error"] < 1 < report["colour_error_before"]
    assert (mannequin[layer[..., 3] == 0] == base[layer[..., 3] == 0]).all()


def test_drifted_render_is_moved_back(base):
    render, mask = painted(base, (90, 60, 60))
    photo = np.full((600, 600, 3), 230, np.uint8)
    photo[150:450, 150:450] = (90, 60, 60)
    _, straight, _ = finish(base, render, mask, photo, "polo")
    _, moved, report = finish(base, np.roll(render, 3, axis=1), np.roll(mask, 3, axis=1), photo, "polo")
    assert 1.5 < report["drift_px"] < 2.5  # 3 px in the render is 2 px on the mannequin
    centre = [np.nonzero(v[500, :, 3] > 127)[0].mean() for v in (straight, moved)]
    assert abs(centre[0] - centre[1]) < 0.6


def test_gap_beside_sleeve_is_found_but_slanted_hem_is_not():
    body, garment = np.zeros((2, 200, 200), bool)
    body[:, 60:120] = True
    garment[20:150, 65:125] = True
    assert max(g[3] for g in side_gaps(garment, body, 14, 12)) == 5
    slanted = np.zeros_like(body)
    for x in range(60, 120):
        slanted[20:100 + (x - 60) // 3, x] = True
    assert side_gaps(slanted, body, 14, 12) == []


def test_pale_zip_pull_is_kept_and_collar_stays_open():
    render = np.full((1000, 1000, 3), 200, np.uint8)  # mannequin surface, at the size of a real render
    render[100:800, 50:350] = (100, 30, 40)
    opening = np.s_[100:200, 190:210]
    render[opening] = 200
    render[200:240, 192:208] = 25  # dark outline of the pull
    render[204:236, 195:205] = 205  # as pale as the mannequin
    mask = (render == (100, 30, 40)).all(axis=2)
    shape = complete_shape(render, mask, np.ones_like(mask), np.zeros_like(mask))
    assert shape[204:236, 195:205].all()
    assert not shape[105:190, 195:205].any()


def test_metal_keeps_its_colour():
    colour = np.full((200, 200, 3), (120, 60, 65), float) / 255
    colour[90:110, 90:110] = 190 / 255
    photo = np.full((600, 600, 3), 230, np.uint8)
    photo[150:450, 150:450] = (80, 15, 25)
    out, _ = match_colour(colour, np.ones((200, 200), bool), photo)
    assert np.abs(out[95:105, 95:105] - 190 / 255).max() < 0.02


@pytest.mark.parametrize("path", PRODUCTS, ids=lambda p: f"{p.parent.name[:2]}-{p.stem}")
def test_product_is_separated_from_its_background(path):
    photo = np.asarray(load_photo(path))
    mask = product_mask(photo)
    assert 0.03 < mask.mean() < 0.85
    edge = np.concatenate([mask[:5].ravel(), mask[-5:].ravel(), mask[:, :5].ravel(), mask[:, -5:].ravel()])
    assert edge.mean() < 0.02


def test_pale_speck_at_the_edge_is_cleared_but_metal_inside_stays():
    alpha, colour = np.zeros((100, 100)), np.full((100, 100, 3), (0.1, 0.1, 0.25))
    alpha[20:80, 20:80] = 1
    colour[20:24, 48:52] = 0.9  # backdrop caught in a corner
    colour[48:54, 48:54] = 0.8  # a button
    background = np.zeros((100, 100), bool)
    background[:, :50] = True
    out, filled = drop_background_specks(alpha, colour, background)
    assert out[20:24, 48:50].max() == 0  # over the backdrop: cleared
    assert out[20:24, 50:52].min() == 1 and filled[20:24, 50:52].max() < 0.3  # over old clothes: fabric
    assert (out[48:54, 48:54] == 1).all() and np.allclose(filled[48:54, 48:54], 0.8)


@pytest.mark.parametrize("key", list(CATEGORIES))
def test_guide_image_only_changes_what_the_model_may_redraw(base, key):
    guide = guide_image(base, key)
    assert (guide[edit_mask(base, key) == 0] == base[edit_mask(base, key) == 0]).all()
    if key in LOWER:  # no grey clothes left below the waist
        assert to_lab(guide)[624:860, 440:680, 0].min() > 44
    elif key != "socks":
        assert guide is base


def belt_scene():
    reference = np.full((300, 600, 3), (88, 88, 99), np.uint8)  # old grey clothes
    render = reference.copy()
    render[130:170, 50:550] = 25
    mask = (render == 25).all(axis=2)
    render[120:180, 270:276] = render[120:180, 324:330] = 190  # buckle frame
    render[120:126, 270:330] = render[174:180, 270:330] = 190
    mask[:, 268:332] &= False
    return reference, render, mask


def test_belt_buckle_is_found_by_comparing_with_the_mannequin():
    reference, render, mask = belt_scene()
    allowed = np.ones(mask.shape, bool)
    assert not add_accessories(render, reference, mask, allowed)[122:178, 272:274].any()
    found = add_accessories(render, reference, mask, allowed, metal=True)
    assert found[124:176, 272:274].all() and found[122:124, 275:325].all()
    assert not found[:100].any() and not found[200:].any()


def test_strip_along_the_shoulder_is_covered():
    body, garment = np.zeros((2, 300, 300), bool)
    body[60:, 50:250] = garment[65:280, 50:250] = True
    render = np.full((300, 300, 3), 200, np.uint8)
    render[garment] = (40, 60, 90)
    _, shape = cover_gaps(render, garment, body, 1, "hoodie")
    assert shape[62:270, 60:240].all()
    _, untouched = cover_gaps(render, garment, body, 1, "cap")
    assert (untouched == garment).all()


def test_tuck_strip_only_touches_the_shirt_just_above_the_band(base):
    from vton.finish import TUCK_ROWS, tuck_strip
    alpha = np.zeros(base.shape[:2], np.uint8)
    alpha[600:900, 440:680] = 255
    allowed = np.ones(base.shape[:2], bool)
    same, changed = tuck_strip(base, base.copy(), alpha, allowed)
    assert changed == 0 and np.array_equal(same, base)
    render = base.copy()
    render[540:600, 430:690] = (render[540:600, 430:690] * 0.85).astype(np.uint8)  # a fold in the tucked shirt
    shown, changed = tuck_strip(base, render, alpha, allowed)
    moved = np.abs(shown.astype(int) - base.astype(int)).max(axis=2) > 2
    ys, xs = np.nonzero(moved)
    assert changed > 0 and ys.min() >= 600 - TUCK_ROWS and ys.max() <= 602
    assert xs.min() >= 440 - 14 and xs.max() <= 680 + 14


def test_highlight_on_fabric_edge_is_kept_but_backdrop_speck_is_cleared():
    from vton.finish import drop_background_specks
    backdrop = np.full((120, 120, 3), (238, 233, 226), np.uint8)
    backdrop[:, 60:] = (150, 150, 150)  # the mannequin's edge on the right
    alpha = np.zeros((120, 120), np.float32)
    alpha[20:100, 30:90] = 1
    colour = np.zeros((120, 120, 3), np.float32)
    colour[...] = np.array([80, 90, 60]) / 255  # olive fabric
    colour[40:50, 62:66] = 0.93  # neutral highlight, over the mannequin
    colour[70:80, 30:34] = backdrop[70, 30] / 255  # leftover backdrop at the outer edge
    background = np.zeros((120, 120), bool)
    background[:, :60] = True
    a, _ = drop_background_specks(alpha, colour, background, backdrop=backdrop)
    assert a[40:50, 62:66].min() == 1
    assert a[70:80, 30:34].max() < 0.5
