"""Typed instructions win over the product photo."""
import pytest

from vton.categories import CATEGORIES, CLOSURE_SENTENCE, build_prompt


def test_without_instructions_closures_follow_the_photo():
    for key in CATEGORIES:
        prompt = build_prompt(key)
        assert CLOSURE_SENTENCE.strip() in prompt and "instruction" not in prompt


@pytest.mark.parametrize("text", ["zip fully closed", "Unzipped halfway.", "collar buttoned", "top button open",
                                  "jacket fastened", "drawcord tied"])
def test_a_closure_instruction_replaces_the_photo_rule(text):
    prompt = build_prompt("half_zip", text)
    assert "Closures stay" not in prompt
    assert f"Follow this instruction even where image 2 differs: {text.rstrip('.')}." in prompt


@pytest.mark.parametrize("text", ["sleeves slightly longer", "relaxed fit", "hem a little lower"])
def test_other_instructions_keep_the_closures_as_photographed(text):
    prompt = build_prompt("polo", text)
    assert CLOSURE_SENTENCE.strip() in prompt and f"differs: {text}." in prompt
