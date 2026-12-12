"""Real mode without an NVIDIA GPU stops at once, with a clear message, before any model is downloaded."""
import pytest
import torch

from vton import app, cli, generate

SHORTS = app.ASSETS / "products" / "07_men_shorts" / "stone_chino.png"


@pytest.fixture
def no_gpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    def download(*args, **kwargs):
        raise AssertionError("a model was loaded")
    monkeypatch.setattr(generate, "encode_prompts", download)
    monkeypatch.setattr(generate, "Renderer", download)
    monkeypatch.setattr(app, "launch", download)


def test_load_models_stops_before_any_download(no_gpu):
    with pytest.raises(app.NoGPU, match="No NVIDIA GPU found.*--demo.*Kaggle"):
        app.load_models()


def test_page_exits_with_the_message(no_gpu, capsys):
    with pytest.raises(SystemExit) as stop:
        app.main([])
    assert stop.value.code == 2
    assert "Error: No NVIDIA GPU found" in capsys.readouterr().err


def test_cli_exits_with_the_message(no_gpu, capsys):
    assert cli.main([str(SHORTS), "--category", "shorts"]) == cli.FAILED
    assert "Error: No NVIDIA GPU found" in capsys.readouterr().err


def test_demo_still_runs_without_a_gpu(no_gpu, tmp_path, capsys):
    assert cli.main([str(SHORTS), "--category", "shorts", "--demo", "--out", str(tmp_path)]) in (cli.PASSED, cli.REVIEW)
