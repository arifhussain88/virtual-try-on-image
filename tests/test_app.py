"""The upload page's logic, with the stand-in models from vton.demo (no GPU)."""
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from vton import app
from vton.io import InputError

PRODUCTS = app.ROOT / "assets" / "Mens_Virtual_Try_On_Assets" / "products"
SHORTS = PRODUCTS / "07_men_shorts" / "forest_technical.png"


@pytest.fixture(scope="module")
def models():
    return app.demo_models()


def test_only_the_measured_mannequin_is_offered_and_accepted(tmp_path, monkeypatch):
    assert "men_mannequin.png" in app.mannequin_choices()
    assert app.load_mannequin("men_mannequin.png").shape == (1402, 1122, 3)
    Image.new("RGB", (1122, 1402), "white").save(tmp_path / "other.png")
    monkeypatch.setattr(app, "MANNEQUINS", tmp_path)
    with pytest.raises(InputError, match="only measured for men_mannequin.png"):
        app.load_mannequin("other.png")
    with pytest.raises(InputError, match="Choose a mannequin"):
        app.load_mannequin("")


def test_bad_uploads_get_clear_messages(tmp_path, models):
    Image.new("RGB", (800, 800), "white").save(tmp_path / "photo.webp")
    (tmp_path / "broken.png").write_bytes(b"not an image")
    Image.new("RGB", (300, 300), "white").save(tmp_path / "tiny.png")
    for name, message in [("photo.webp", "Use JPEG or PNG"), ("broken.png", "not a readable image"),
                          ("tiny.png", "at least 400px")]:
        with pytest.raises(InputError, match=message):
            app.detect(models, str(tmp_path / name))
    with pytest.raises(InputError, match="Upload a product photo"):
        app.generate(models, None, "men_mannequin.png", "Shorts")
    with pytest.raises(InputError, match="Choose the garment type"):
        app.generate(models, str(SHORTS), "men_mannequin.png", None)


def test_detection_fills_the_dropdown(models):
    class Guess:
        def category(self, photo, labels):
            return "shorts", 0.87

    label, note = app.detect(app.Models(None, None, None, Guess()), str(SHORTS))
    assert label == "Shorts" and "87% sure" in note
    assert app.detect(models, str(SHORTS))[0] is None  # no detection model: the user chooses


def test_generate_saves_both_pngs_and_reports_the_checks(tmp_path, models):
    steps = []
    result, files, name = app.generate(models, str(SHORTS), "men_mannequin.png", "Shorts",
                                       progress=lambda f, desc: steps.append((f, desc)), out=tmp_path)
    assert name == "technical-shorts-forest"
    assert all(p.is_file() and p.name.startswith(name) for p in files.values())
    mannequin = np.asarray(Image.open(files["mannequin"]))
    layer = np.asarray(Image.open(files["transparent"]))
    assert mannequin.shape[:2] == layer.shape[:2] == (1402, 1122) and layer.shape[2] == 4
    solid = layer[..., 3] == 255
    assert solid.any() and (mannequin[solid][:, :3] == layer[solid][:, :3]).all()
    assert len(steps) == app.ATTEMPTS * 2 + 1 and all(0 < f < 1 for f, _ in steps)
    rows = dict((text, ok) for ok, text in app.check_rows(result))
    assert rows["Both PNGs line up pixel for pixel"] and "Waistband clean and level" in rows
    page = app.status_html(result, name)
    assert ("Passed" if result["status"] == "pass" else "Needs review") in page and name in page
    assert len(app.attempt_gallery(result)) == len(result["candidates"])


def test_progress_reaches_a_tracker_that_counts_as_false(tmp_path, models):
    class Tracker(list):  # like gr.Progress: empty, so bool() is False
        def __call__(self, fraction, desc=None):
            self.append(desc)

    tracker = Tracker()
    assert not tracker
    app.generate(models, str(SHORTS), "men_mannequin.png", "Shorts", progress=tracker, out=tmp_path)
    assert "Attempt 1 of 3: rendering" in tracker and tracker[-1] == "Checking the results"


def test_tops_do_not_list_the_waistband_check(tmp_path, models):
    polo = PRODUCTS / "01_men_polo" / "midnight_pique.png"
    result, _, _ = app.generate(models, str(polo), "men_mannequin.png", "Polo shirt", out=tmp_path)
    assert "Waistband clean and level" not in [text for _, text in app.check_rows(result)]


def test_page_builds(models):
    pytest.importorskip("gradio")
    assert app.build(models) is not None


def test_page_has_no_instructions_box(models):
    import gradio as gr
    page = app.build(models)
    boxes = [b for b in page.blocks.values() if isinstance(b, gr.Textbox)]
    assert boxes == []  # closures always follow the photo, so a free-text box would promise too much
    labels = [getattr(b, "label", None) for b in page.blocks.values()]
    assert "Mannequin" in labels and "Garment type" in labels


def test_each_result_image_has_a_zoom_button_that_resets_on_generate(models):
    import gradio as gr
    page = app.build(models)
    images = {b.elem_id: b for b in page.blocks.values() if isinstance(b, gr.Image) and b.elem_id in app.RESULT_IMAGES}
    assert set(images) == set(app.RESULT_IMAGES)
    for image in images.values():
        zoom = [b for b in image.buttons if isinstance(b, gr.Button)]
        assert len(zoom) == 1 and zoom[0].value == "Zoom: Fit"
        assert {"download", "fullscreen"} <= set(image.buttons)
    scripts = [d.get("js") or "" for d in page.config["dependencies"]]
    for elem_id in app.RESULT_IMAGES:
        assert any(f"('{elem_id}', false)" in js for js in scripts)  # its button steps the zoom
        assert any(f"('{elem_id}', true)" in js for js in scripts)   # Generate puts it back to Fit
    assert app.ZOOM_LEVELS == ["Fit", "100%", "200%"]
