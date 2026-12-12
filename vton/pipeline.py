"""The whole workflow for one product photo: plan, render attempts, finish, check, choose, save."""
import json
import re
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .categories import CATEGORIES, LOWER, build_prompt, edit_mask, guide_image, model_inputs
from .finish import finish
from .io import InputError
from .place import GUIDED, LEG_NARROW, PLACED, guided_region, legwear_guide, place_hat
from .generate import MAX_DETAILS
from .quality import checks, flags, penalty, photo_warnings

GUIDED_PROMPT = (" Image 1 already shows the {label} roughly in place: keep its cut, leg width, length, pockets "
                 "and details, and make it sit naturally on the body with soft folds.")


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def output_name(stem: str, key: str, product: str = "", colour: str = "") -> str:
    """The brief's product-color pattern, e.g. olive_cargo.png as pants -> cargo-pants-olive.

    Without overrides the photo's file name is read as colour first, then style (as in all supplied photos).
    """
    words = [w for w in re.split(r"[^A-Za-z0-9]+", stem) if w]
    colour = colour or (words[0] if words else "colour")
    if not product:
        kind = key.replace("_", "-")
        style = "-".join(words[1:])
        product = f"{style}-{kind}" if style and kind not in style else (style or kind)
    return f"{_slug(product)}-{_slug(colour)}"


WORN_MARGIN = 8.0  # penalty points a more worn-looking legwear attempt may give away


def choose(candidates):
    """The attempt with the lowest penalty, except for legwear: product similarity compares with a flat-laid photo,
    so it slightly favours the flatter, boxier shape. Among guided attempts without failed checks and within
    WORN_MARGIN of the best, take the one whose legs were narrowed most (the most naturally worn)."""
    best = min(candidates, key=lambda c: c["penalty"])
    worn = [c for c in candidates if c.get("narrow") is not None and not c["flags"]
            and c["penalty"] <= best["penalty"] + WORN_MARGIN]
    if worn and not best["flags"]:
        return min(worn, key=lambda c: (c["narrow"], c["penalty"]))
    return best


def plan_attempts(base, photo, product, key, instructions="", attempts=3):
    """What each attempt shows the model: a list of dicts with seed, guide image, region and prompt."""
    label = CATEGORIES[key].label
    prompt = build_prompt(key, instructions)
    cleaned = guide_image(base, key)
    jobs = []
    if key in GUIDED:  # the product itself as the shape guide, plus one attempt without it
        for seed in range(attempts):
            with_product = seed < attempts - 1 or attempts == 1
            narrow = LEG_NARROW[min(seed, len(LEG_NARROW) - 1)] if with_product else None
            if with_product:  # each guided attempt narrows the legs a little differently
                alpha, colour = legwear_guide(base, photo, product, narrow)
                shown = np.uint8(np.round((colour * alpha[..., None] + cleaned / 255 * (1 - alpha[..., None])) * 255))
                region = guided_region(base, key, alpha)
            jobs.append(dict(seed=seed, guide="product" if with_product else "plain", narrow=narrow,
                             image=shown if with_product else cleaned,
                             region=region if with_product else edit_mask(base, key),
                             prompt=prompt + (GUIDED_PROMPT.format(label=label) if with_product else "")))
    else:
        for seed in range(attempts):
            jobs.append(dict(seed=seed, guide="plain", image=cleaned, region=edit_mask(base, key), prompt=prompt))
    return jobs


class TryOn:
    """Runs the workflow. Parts are passed in so the GPU models load once and tests can use stand-ins.

    renderer: generate.Renderer        segmenter: segment.Segmenter
    embed:    prompt -> embeddings     similarity: quality.Similarity (optional)
    """

    def __init__(self, base, renderer=None, segmenter=None, embed=None, similarity=None):
        self.base, self.renderer, self.segmenter = base, renderer, segmenter
        self.embed, self.similarity = embed, similarity

    def detect(self, photo: Image.Image):
        if self.similarity is None:
            return None, 0.0
        return self.similarity.category(photo, {k: c.label for k, c in CATEGORIES.items()})

    def run(self, photo: Image.Image, key=None, instructions="", attempts=3, progress=print, details=()):
        """photo: the front view. details: optional close-ups of the same product (up to MAX_DETAILS are used)."""
        started = time.time()
        notes, warnings = [], []
        if key is None:
            key, chance = self.detect(photo)
            if key is None:
                raise InputError("Choose the garment type: it could not be detected.")
            notes.append(f"Garment type detected as {CATEGORIES[key].label} ({chance:.0%} sure).")
        if key not in CATEGORIES:
            raise InputError(f"Unknown garment type: {key}")
        pixels = np.asarray(photo.convert("RGB"))
        product, confidence = self.segmenter.product_mask(photo)
        if product.mean() < 0.02:
            raise InputError("No garment found in the photo. Use a plain studio photo of one garment.")
        warnings += photo_warnings(pixels, product, confidence)
        details = list(details)
        if details and key in PLACED:
            notes.append("Detail views are not needed here: the product photo itself is placed on the head.")
        elif details:
            notes.append(f"Used {min(len(details), MAX_DETAILS)} detail view(s) as extra references."
                         + (f" Only the first {MAX_DETAILS} are used." if len(details) > MAX_DETAILS else ""))

        candidates = []
        if key in PLACED:
            progress("Placing the product photo on the head")
            mannequin, layer, report = place_hat(self.base, pixels, product, key)
            candidates.append(dict(seed=0, guide="product photo", mannequin=mannequin, layer=layer,
                                   report=report, seconds=round(time.time() - started, 1)))
        else:
            for job in plan_attempts(self.base, pixels, product, key, instructions, attempts):
                progress(f"Attempt {job['seed'] + 1} of {attempts}: rendering")
                t = time.time()
                image, mask = model_inputs(self.base, key, guide=job["image"], region=job["region"])
                render = self.renderer.render("inpaint", image, mask, photo, self.embed(job["prompt"]), job["seed"],
                                              details=[] if key in PLACED else details)
                progress(f"Attempt {job['seed'] + 1} of {attempts}: cutting out")
                garment, sure = self.segmenter.garment_mask(render, key)
                if garment.sum() < 0.002 * garment.size:  # the model drew no garment: skip this attempt
                    notes.append(f"Attempt {job['seed'] + 1} was skipped: no garment was found in the render.")
                    continue
                mannequin, layer, report = finish(self.base, np.asarray(render), garment, pixels, key,
                                                  region=job["region"], product=product)
                report["confidence"] = round(sure, 3)
                candidates.append(dict(seed=job["seed"], guide=job["guide"], narrow=job.get("narrow"),
                                       render=render, mannequin=mannequin,
                                       layer=layer, report=report, seconds=round(time.time() - t, 1)))

        if not candidates:
            raise RuntimeError("No attempt produced a garment. Try again, or use a clearer front photo.")
        progress("Checking the results")
        similarity = (self.similarity.compare(photo, [c["layer"] for c in candidates])
                      if self.similarity else [None] * len(candidates))
        for c, s in zip(candidates, similarity):
            c["checks"] = checks(self.base, c["layer"], c["report"], key, s)
            if key in PLACED:  # the product photo itself: these checks do not apply
                c["checks"] = {k: v for k, v in c["checks"].items() if k in ("product_similarity",)}
            c["flags"] = flags(c["checks"]) + ([] if c["report"].get("overlay_max_diff", 0) == 0 else ["overlay"])
            c["penalty"] = penalty(c["checks"])
        best = choose(candidates)
        status = "needs_review" if best["flags"] or warnings else "pass"
        notes += warnings + [f"Check failed: {f.replace('_', ' ')}" for f in best["flags"]]
        return dict(key=key, label=CATEGORIES[key].label, candidates=candidates, best=best, status=status,
                    notes=notes, seconds=round(time.time() - started, 1))


def preview(base, photo, best) -> Image.Image:
    """Labelled sheet: product, result, and the transparent layer on checkerboard, white, dark and the original base."""
    layer = Image.fromarray(best["layer"])
    ys, xs = np.nonzero(best["layer"][..., 3] > 20)
    pad = 60
    box = (max(0, xs.min() - pad), max(0, ys.min() - pad),
           min(base.shape[1], xs.max() + pad), min(base.shape[0], ys.max() + pad))
    board = Image.new("RGBA", layer.size, "white")
    draw = ImageDraw.Draw(board)
    for y in range(0, layer.height, 16):
        for x in range((y // 16) % 2 * 16, layer.width, 32):
            draw.rectangle([x, y, x + 15, y + 15], fill=(214, 214, 214, 255))

    def on(background):
        return Image.alpha_composite(background, layer).convert("RGB").crop(box)

    tiles = [("Product photo", photo.convert("RGB")),
             ("Mannequin PNG", Image.fromarray(best["mannequin"]).crop(box)),
             ("Transparent PNG", on(board)),
             ("On white", on(Image.new("RGBA", layer.size, (255, 255, 255, 255)))),
             ("On dark", on(Image.new("RGBA", layer.size, (28, 28, 28, 255)))),
             ("On the original base", on(Image.fromarray(base).convert("RGBA")))]
    h, caption, gap = 600, 34, 24
    tiles = [(name, im.resize((round(im.width * h / im.height), h), Image.LANCZOS)) for name, im in tiles]
    sheet = Image.new("RGB", (sum(im.width for _, im in tiles) + gap * (len(tiles) - 1), h + caption), "white")
    draw = ImageDraw.Draw(sheet)
    x = 0
    for name, im in tiles:
        draw.text((x + 6, 8), name, fill=(40, 40, 40), font_size=20)
        sheet.paste(im, (x, caption))
        x += im.width + gap
    return sheet


def save(result, base, photo, folder, name, keep_attempts=True) -> dict:
    """Write <name>_mannequin.png, <name>_transparent.png, <name>_preview.png and <name>_report.json."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    best = result["best"]
    Image.fromarray(best["mannequin"]).save(folder / f"{name}_mannequin.png")
    Image.fromarray(best["layer"]).save(folder / f"{name}_transparent.png")
    preview(base, photo, best).save(folder / f"{name}_preview.png")
    if keep_attempts:
        for c in result["candidates"]:
            if "render" in c:
                c["render"].save(folder / f"{name}_attempt{c['seed'] + 1}_render.png")
            Image.fromarray(c["mannequin"]).save(folder / f"{name}_attempt{c['seed'] + 1}_mannequin.png")
    report = dict(
        product=name, garment_type=result["label"], status=result["status"], notes=result["notes"],
        chosen_attempt=best["seed"] + 1, seconds=result["seconds"],
        output_size=list(best["layer"].shape[1::-1]),
        attempts=[dict(attempt=c["seed"] + 1, guide=c["guide"], seconds=c["seconds"], penalty=c["penalty"],
                       flags=c["flags"], checks=c["checks"],
                       colour_error_after=c["report"].get("colour_error"),
                       opaque_pixels_match=c["report"].get("opaque_mismatch_px") == 0,
                       overlay_identical=c["report"].get("overlay_max_diff") == 0,
                       shirt_tuck_px=c["report"].get("shirt_tuck_px", 0))
                  for c in result["candidates"]])
    (folder / f"{name}_report.json").write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")
    return report
