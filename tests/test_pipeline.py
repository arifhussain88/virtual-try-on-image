import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from vton.categories import CATEGORIES, model_inputs
from vton.colour import product_mask
from vton.io import load_photo
from vton.pipeline import TryOn, plan_attempts, save
from vton.place import legwear_guide, place_hat
from vton.quality import checks, flags, penalty, uncovered_old_clothes, waist_roughness

ASSETS = Path(__file__).resolve().parents[1] / "assets" / "Mens_Virtual_Try_On_Assets"
PRODUCTS = ASSETS / "products"


@pytest.fixture(scope="module")
def base():
    return np.asarray(load_photo(ASSETS / "00_mannequin" / "men_mannequin.png"))


def product(folder, name):
    photo = load_photo(PRODUCTS / folder / f"{name}.png")
    return photo, product_mask(np.asarray(photo))


class FakeRenderer:
    """Returns what it was shown, so a product-guided attempt comes back as the placed product."""

    def render(self, mode, image, mask, photo, embeds, seed, details=()):
        self.details = list(details)
        return image


class FakeSegmenter:
    def __init__(self, base):
        self.base = base

    def product_mask(self, photo):
        return product_mask(np.asarray(photo)), 0.99

    def garment_mask(self, render, key):
        shown, _ = model_inputs(self.base, key)
        diff = np.abs(np.asarray(render, np.int16) - np.asarray(shown, np.int16)).max(axis=2)
        return diff > 25, 0.99


@pytest.mark.parametrize("key,folder,name", [("cap", "10_men_caps", "navy_six_panel"),
                                             ("beanie", "11_men_beanies", "moss_waffle")])
def test_hat_is_the_product_photo_on_the_head(base, key, folder, name):
    photo, mask = product(folder, name)
    mannequin, layer, report = place_hat(base, np.asarray(photo), mask, key)
    alpha = layer[..., 3]
    ys, xs = np.nonzero(alpha > 127)
    assert report["overlay_max_diff"] == 0 and report["opaque_mismatch_px"] == 0
    assert ys.min() < 30 and 60 < ys.max() < 160          # sits on the crown, above the chin
    assert abs((xs.min() + xs.max()) / 2 - 559) < 6       # centred on the head
    assert 105 < xs.max() - xs.min() < 160                # a little wider than the head
    photo_rgb = np.asarray(photo)[mask].mean(axis=0)
    assert np.abs(layer[alpha == 255][:, :3].mean(axis=0) - photo_rgb).max() < 12


@pytest.mark.parametrize("folder,name", [("06_men_trousers", "navy_pleated"), ("05_men_jogger_pants", "black_tapered"),
                                         ("07_men_shorts", "stone_chino")])
def test_legwear_guide_starts_at_the_waist_and_follows_the_legs(base, folder, name):
    photo, mask = product(folder, name)
    alpha, _ = legwear_guide(base, np.asarray(photo), mask)
    solid = alpha > 0.5
    rows = np.flatnonzero(solid.any(axis=1))
    assert 594 <= rows[0] <= 606
    assert rows[-1] <= 1275                               # never past the ankles
    if "shorts" not in folder:
        hem = np.flatnonzero(solid[rows[-1] - 5])
        assert hem.min() < 460 and hem.max() > 655        # each hem around its own ankle
        assert solid[rows[-1] - 5, 540:580].sum() < 10    # with a gap between the legs


@pytest.mark.parametrize("folder,name", [("06_men_trousers", "navy_pleated"), ("05_men_jogger_pants", "black_tapered")])
def test_legwear_guide_is_narrowed_to_a_worn_width(base, folder, name):
    from vton.place import _legs
    from vton.quality import old_clothes
    photo, mask = product(folder, name)
    flat, _ = legwear_guide(base, np.asarray(photo), mask, narrow=1.0)
    worn, _ = legwear_guide(base, np.asarray(photo), mask, narrow=0.74)
    legs, shorts = _legs(base), old_clothes(base)
    for y in (950, 1100):  # knee and shin: narrower than laid flat, but the mannequin's leg stays covered
        assert (worn[y] > 0.5).sum() < 0.9 * (flat[y] > 0.5).sum()
        leg = np.flatnonzero(legs[y, 400:720]) + 400
        assert (worn[y, leg] > 0.5).mean() > 0.97
    hips = slice(640, 800)  # the mannequin's own shorts stay hidden at the hips
    assert ((worn[hips] < 0.5) & shorts[hips]).sum() < 50
    outer = np.array([np.flatnonzero(worn[y] > 0.5).min() for y in range(640, 900, 10)], float)
    line = np.linspace(outer[0], outer[-1], len(outer))
    assert np.abs(outer - line).max() < 14  # hip to thigh runs smoothly, with no bulge
    assert np.abs(np.diff(outer, 2)).max() < 6


def test_plan_shows_legwear_product_in_two_of_three_attempts(base):
    photo, mask = product("04_men_pants", "olive_cargo")
    jobs = plan_attempts(base, np.asarray(photo), mask, "pants")
    assert [j["guide"] for j in jobs] == ["product", "product", "plain"]
    assert "leg width" in jobs[0]["prompt"] and jobs[0]["region"].sum() > jobs[2]["region"].sum()
    tops = plan_attempts(base, np.asarray(photo), mask, "polo")
    assert {j["guide"] for j in tops} == {"plain"}


def test_waist_roughness_and_uncovered_clothes(base):
    alpha = np.zeros(base.shape[:2], np.uint8)
    alpha[600:1260, 430:690] = 255
    assert waist_roughness(alpha, "trousers") < 1
    assert uncovered_old_clothes(base, alpha, "trousers") == 0
    ragged = alpha.copy()
    for x in range(440, 680, 20):
        ragged[600:614, x:x + 8] = 0
    assert waist_roughness(ragged, "trousers") > 3
    holed = alpha.copy()
    holed[700:740, 480:540] = 0                           # the grey shorts show through
    assert uncovered_old_clothes(base, holed, "trousers") > 1000


def test_penalty_prefers_the_clean_attempt():
    clean = dict(segmentation_confidence=0.99, uncovered_old_clothes_px=0, waist_roughness_px=0.5,
                 side_gap_px=0, drift_px=0.1, render_colour_error=8.0)
    holed = dict(clean, uncovered_old_clothes_px=900)
    assert penalty(clean) < penalty(holed) and flags(clean) == [] and flags(holed) == ["uncovered_old_clothes_px"]


@pytest.mark.parametrize("key,folder,name", [("trousers", "06_men_trousers", "charcoal_flat_front"),
                                             ("beanie", "11_men_beanies", "charcoal_ribbed")])
def test_whole_run_saves_aligned_outputs_and_report(base, tmp_path, key, folder, name):
    photo, _ = product(folder, name)
    tryon = TryOn(base, FakeRenderer(), FakeSegmenter(base), embed=lambda prompt: None)
    result = tryon.run(photo, key, attempts=3, progress=lambda message: None)
    report = save(result, base, photo, tmp_path, f"{folder}-{name}")
    mannequin = np.asarray(Image.open(tmp_path / f"{folder}-{name}_mannequin.png"))
    layer = np.asarray(Image.open(tmp_path / f"{folder}-{name}_transparent.png"))
    assert mannequin.shape[:2] == layer.shape[:2] == base.shape[:2]
    assert (tmp_path / f"{folder}-{name}_preview.png").exists()
    saved = json.loads((tmp_path / f"{folder}-{name}_report.json").read_text())
    assert saved == json.loads(json.dumps(report, default=float))
    assert saved["status"] in ("pass", "needs_review")
    assert all(a["overlay_identical"] and a["opaque_pixels_match"] for a in saved["attempts"])
    assert len(saved["attempts"]) == (1 if key == "beanie" else 3)


def test_unknown_type_and_empty_photo_are_refused(base):
    from vton.io import InputError
    tryon = TryOn(base, FakeRenderer(), FakeSegmenter(base), embed=lambda prompt: None)
    with pytest.raises(InputError):
        tryon.run(Image.new("RGB", (800, 800), (240, 240, 240)), "polo", progress=lambda m: None)
    with pytest.raises(InputError):
        tryon.run(load_photo(PRODUCTS / "01_men_polo" / "midnight_pique.png"), "kilt", progress=lambda m: None)


def test_shirt_above_a_curved_waistband_is_not_a_gap(base):
    alpha = np.zeros(base.shape[:2], np.uint8)
    for x in range(420, 700):
        top = 600 - round(14 * ((x - 560) / 140) ** 2)   # the band's ends rise higher than its middle
        alpha[top:1260, x] = 255
    alpha[1000:1260, 545:575] = 0                         # the gap between the legs
    assert uncovered_old_clothes(base, alpha, "trousers") == 0
    belt = np.zeros(base.shape[:2], np.uint8)
    belt[596:630, 430:690] = 255
    assert uncovered_old_clothes(base, belt, "belt") == 0
    belt[605:620, 520:560] = 0                            # a hole in the belt itself
    assert uncovered_old_clothes(base, belt, "belt") > 400


def test_shorts_below_a_long_top_are_not_a_gap(base):
    alpha = np.zeros(base.shape[:2], np.uint8)
    alpha[230:640, 420:700] = 255                         # body, hem at 640
    alpha[260:720, 330:420] = alpha[260:720, 700:790] = 255  # sleeves hanging past the hem
    assert uncovered_old_clothes(base, alpha, "half_zip") == 0
    alpha[500:530, 520:560] = 0                           # a real hole in the front
    assert uncovered_old_clothes(base, alpha, "half_zip") > 800


def test_all_supplied_photos_are_trusted_but_blurred_or_tiny_ones_are_flagged():
    from vton.quality import photo_warnings
    import cv2
    for path in sorted(PRODUCTS.glob("*/*.png")):
        photo = np.asarray(load_photo(path))
        mask = product_mask(photo)
        assert photo_warnings(photo, mask, 0.99) == [], path.name
    photo = np.asarray(load_photo(PRODUCTS / "06_men_trousers" / "navy_pleated.png"))
    mask = product_mask(photo)
    small = cv2.resize(photo, None, fx=0.4, fy=0.4, interpolation=cv2.INTER_AREA)
    enlarged = cv2.resize(small, photo.shape[1::-1], interpolation=cv2.INTER_CUBIC)
    assert any("blurred" in w for w in photo_warnings(enlarged, mask, 0.99))
    assert any("small" in w for w in photo_warnings(small, cv2.resize(mask.astype(np.uint8), small.shape[1::-1]) > 0, 0.99))


def test_detail_views_reach_the_model_and_the_report(base, tmp_path):
    photo, _ = product("02_men_half_zip_midlayer", "burgundy_fleece")
    detail = photo.crop((200, 0, 450, 250))  # the zip and collar
    renderer = FakeRenderer()
    tryon = TryOn(base, renderer, FakeSegmenter(base), embed=lambda prompt: None)
    with pytest.raises(RuntimeError, match="No attempt"):  # the stand-in draws nothing for a top
        tryon.run(photo, "half_zip", attempts=1, progress=lambda m: None, details=[detail])
    assert len(renderer.details) == 1


def test_detail_views_are_noted_in_the_report(base):
    photo, _ = product("06_men_trousers", "navy_pleated")
    detail = photo.crop((150, 0, 450, 200))  # the waistband
    tryon = TryOn(base, FakeRenderer(), FakeSegmenter(base), embed=lambda prompt: None)
    result = tryon.run(photo, "trousers", attempts=2, progress=lambda m: None, details=[detail, detail, detail])
    assert any("Used 2 detail view(s)" in n and "Only the first 2" in n for n in result["notes"])


def test_output_names_follow_product_color():
    from vton.pipeline import output_name
    assert output_name("olive_cargo", "pants") == "cargo-pants-olive"
    assert output_name("terracotta_johnny_collar", "polo") == "johnny-collar-polo-terracotta"
    assert output_name("sage_stand_collar", "half_zip") == "stand-collar-half-zip-sage"
    assert output_name("IMG_0042", "hoodie", product="Kangaroo Hoodie", colour="Oatmeal") == "kangaroo-hoodie-oatmeal"


def test_choose_prefers_the_most_worn_legwear_within_the_margin():
    from vton.pipeline import WORN_MARGIN, choose
    a = dict(seed=0, narrow=0.82, flags=[], penalty=30.0)
    b = dict(seed=1, narrow=0.74, flags=[], penalty=30.0 + WORN_MARGIN - 1)
    plain = dict(seed=2, narrow=None, flags=[], penalty=20.0)
    assert choose([a, b])["seed"] == 1
    assert choose([a, dict(b, penalty=30.0 + WORN_MARGIN + 1)])["seed"] == 0
    assert choose([a, dict(b, flags=["side_gap"])])["seed"] == 0
    assert choose([a, b, plain])["seed"] == 2  # a clearly better plain attempt still wins
    tops = [dict(seed=i, flags=[], penalty=p) for i, p in enumerate((33.0, 31.0, 32.0))]
    assert choose(tops)["seed"] == 1
