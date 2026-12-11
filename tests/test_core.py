from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from vton.categories import BASE_SIZE, CATEGORIES, MAX_PIXELS, edit_mask, model_inputs
from vton.compose import alignment_report, build_outputs
from vton.io import InputError, load_photo

BASE = Path(__file__).parents[1] / "assets/Mens_Virtual_Try_On_Assets/00_mannequin/men_mannequin.png"


@pytest.fixture(scope="module")
def base():
    return np.asarray(load_photo(BASE))


def test_outputs_align_after_saving(base, tmp_path):
    rng = np.random.default_rng(0)
    colour = rng.integers(0, 256, base.shape, np.uint8)
    alpha = rng.choice(np.array([0, 1, 90, 254, 255], np.uint8), base.shape[:2])
    for name, arr in zip(("m.png", "t.png"), build_outputs(base, colour, alpha)):
        Image.fromarray(arr).save(tmp_path / name)
    m, t = (np.asarray(Image.open(tmp_path / n)) for n in ("m.png", "t.png"))
    assert (m.shape[1], m.shape[0]) == BASE_SIZE
    assert alignment_report(base, m, t) == {"size_matches": True, "opaque_mismatch_px": 0, "overlay_max_diff": 0}
    assert (m[alpha == 0] == base[alpha == 0]).all()


def test_report_detects_shift(base):
    colour = np.random.default_rng(1).integers(0, 256, base.shape, np.uint8)
    alpha = np.zeros(base.shape[:2], np.uint8)
    alpha[300:600, 300:600] = 255
    m, t = build_outputs(base, colour, alpha)
    assert alignment_report(base, m, np.roll(t, 1, axis=1))["opaque_mismatch_px"] > 0


@pytest.mark.parametrize("key", CATEGORIES)
def test_region_fits_crop_and_model(base, key):
    x0, y0, x1, y1 = CATEGORIES[key].crop
    assert 0 <= x0 < x1 <= BASE_SIZE[0] and 0 <= y0 < y1 <= BASE_SIZE[1]
    mask = edit_mask(base, key)
    assert mask.any()
    assert mask[y0:y1, x0:x1].sum() == mask.sum(), "edit area leaves the crop"
    image, m = model_inputs(base, key)
    assert image.size == m.size and image.width % 16 == image.height % 16 == 0
    assert image.width * image.height <= MAX_PIXELS
    assert abs(image.width / image.height / ((x1 - x0) / (y1 - y0)) - 1) < 0.03


def test_input_errors(tmp_path):
    with pytest.raises(InputError, match="not found"):
        load_photo(tmp_path / "no.png")
    (tmp_path / "text.png").write_text("hello")
    with pytest.raises(InputError, match="not a readable"):
        load_photo(tmp_path / "text.png")
    Image.new("RGB", (500, 500)).save(tmp_path / "x.webp")
    with pytest.raises(InputError, match="Unsupported"):
        load_photo(tmp_path / "x.webp")
    Image.new("RGB", (100, 900)).save(tmp_path / "small.png")
    with pytest.raises(InputError, match="at least"):
        load_photo(tmp_path / "small.png")
    data = BASE.read_bytes()
    (tmp_path / "cut.png").write_bytes(data[: len(data) // 2])
    with pytest.raises(InputError, match="damaged"):
        load_photo(tmp_path / "cut.png")
