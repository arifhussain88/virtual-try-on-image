"""Closures follow the product photo; typed instructions are added to the prompt.

On the GPU (Kaggle, 2026-12-12) "zip fully closed" left the half-zip open in every attempt, even with the
instruction placed first and repeated: the 4-step model copies the reference photo, so the prompt says so.
"""
from vton.categories import CATEGORIES, build_prompt

CLOSURES = "Closures stay exactly as open or closed as in image 2."


def test_closures_follow_the_photo_for_every_type():
    for key in CATEGORIES:
        assert CLOSURES in build_prompt(key)


def test_instruction_is_added_after_the_copy_rules():
    prompt = build_prompt("polo", "  sleeves slightly longer. ")
    assert " sleeves slightly longer. " in prompt
    assert prompt.index(CLOSURES) < prompt.index("sleeves slightly longer")
    assert build_prompt("polo", "") == build_prompt("polo")
