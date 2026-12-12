"""The command line, with the stand-in models from vton.demo (no GPU)."""
import json

import numpy as np
import pytest
from PIL import Image

from vton import app, cli
from vton.demo import DemoRenderer, DemoSegmenter

PRODUCTS = app.ASSETS / "products"
SHORTS = PRODUCTS / "07_men_shorts" / "stone_chino.png"


def run(capsys, *argv):
    code = cli.main([str(a) for a in argv])
    out, err = capsys.readouterr()
    return code, out, err


def test_writes_both_pngs_preview_and_report(tmp_path, capsys):
    code, out, err = run(capsys, SHORTS, "--category", "shorts", "--out", tmp_path, "--demo")
    folder = tmp_path / "chino-shorts-stone"
    report = json.loads((folder / "chino-shorts-stone_report.json").read_text())
    assert code == (cli.PASSED if report["status"] == "pass" else cli.REVIEW)
    assert ("Passed" if code == cli.PASSED else "Needs review") in out
    mannequin = np.asarray(Image.open(folder / "chino-shorts-stone_mannequin.png"))
    layer = np.asarray(Image.open(folder / "chino-shorts-stone_transparent.png"))
    assert mannequin.shape[:2] == layer.shape[:2] == (1402, 1122)
    solid = layer[..., 3] == 255
    assert (mannequin[solid][:, :3] == layer[solid][:, :3]).all()
    assert (folder / "chino-shorts-stone_preview.png").is_file()
    assert "Attempt 1 of 3: rendering" in err            # progress goes to stderr, results to stdout
    assert str(folder / "chino-shorts-stone_transparent.png") in out


def test_flagged_result_exits_with_1(tmp_path, capsys):
    polo = PRODUCTS / "01_men_polo" / "midnight_pique.png"  # the stand-in paste leaves the grey tee showing
    code, out, _ = run(capsys, polo, "--category", "polo", "--out", tmp_path, "--demo", "--name", "test-polo")
    assert code == cli.REVIEW and "Needs review" in out and "Check failed" in out
    assert (tmp_path / "test-polo" / "test-polo_mannequin.png").is_file()


@pytest.mark.parametrize("make,args,message", [
    (lambda d: (d / "photo.webp", Image.new("RGB", (800, 800)).save(d / "photo.webp")), [], "Use JPEG or PNG"),
    (lambda d: (d / "tiny.png", Image.new("RGB", (300, 300)).save(d / "tiny.png")), [], "at least 400px"),
    (lambda d: (d / "nothing.png", None), [], "File not found"),
    (lambda d: (SHORTS, None), ["--mannequin", "other.png"], "only measured for"),
    (lambda d: (SHORTS, None), ["--name", "../escape"], "--name"),
    (lambda d: (SHORTS, None), ["--no-category-on-purpose"], None),
])
def test_bad_input_exits_with_2_and_a_clear_message(tmp_path, capsys, make, args, message):
    photo, _ = make(tmp_path)
    if message is None:  # unknown option: argparse's own usage error, also exit code 2
        with pytest.raises(SystemExit) as stop:
            cli.main([str(photo), *args])
        assert stop.value.code == cli.BAD_INPUT
        return
    code, out, err = run(capsys, photo, "--category", "shorts", "--out", tmp_path, "--demo", *args)
    assert code == cli.BAD_INPUT and message in err and out == ""
    assert not any(tmp_path.glob("*/*_mannequin.png"))  # nothing written


def test_demo_without_category_asks_for_it(tmp_path, capsys):
    code, _, err = run(capsys, SHORTS, "--out", tmp_path, "--demo")
    assert code == cli.BAD_INPUT and "--category" in err


def test_unknown_category_is_refused(capsys):
    with pytest.raises(SystemExit) as stop:
        cli.main([str(SHORTS), "--category", "scarf"])
    assert stop.value.code == cli.BAD_INPUT and "invalid choice" in capsys.readouterr().err


def test_type_is_detected_when_not_given(tmp_path, capsys):
    class Likeness:
        def category(self, photo, labels):
            return "shorts", 0.91

        def compare(self, photo, layers):
            return [0.8] * len(layers)

    models = app.Models(DemoRenderer(), DemoSegmenter, embed=lambda prompt: prompt, similarity=Likeness())
    code = cli.main([str(SHORTS), "--out", str(tmp_path)], models=models)
    out = capsys.readouterr().out
    assert code in (cli.PASSED, cli.REVIEW) and "detected as shorts (91% sure)" in out
    assert (tmp_path / "chino-shorts-stone" / "chino-shorts-stone_report.json").is_file()
