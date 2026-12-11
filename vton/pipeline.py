"""The whole workflow for one product photo: plan, render attempts, finish, check, choose, save."""
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .categories import CATEGORIES, LOWER, build_prompt, edit_mask, guide_image, model_inputs
from .finish import finish
from .io import InputError
from .place import GUIDED, PLACED, guided_region, legwear_guide, place_hat
from .quality import checks, flags, penalty

GUIDED_PROMPT = (" Image 1 already shows the {label} roughly in place: keep its cut, leg width, length, pockets "
                 "and details, and make it sit naturally on the body with soft folds.")


def plan_attempts(base, photo, product, key, instructions="", attempts=3):
    """What each attempt shows the model: a list of dicts with seed, guide image, region and prompt."""
    label = CATEGORIES[key].label
    prompt = build_prompt(key, instructions)
    cleaned = guide_image(base, key)
    jobs = []
    if key in GUIDED:  # the product itself as the shape guide, plus one attempt without it
        alpha, colour = legwear_guide(base, photo, product)
        shown = np.uint8(np.round((colour * alpha[..., None] + cleaned / 255 * (1 - alpha[..., None])) * 255))
        region = guided_region(base, key, alpha)
        for seed in range(attempts):
            with_product = seed < attempts - 1 or attempts == 1
            jobs.append(dict(seed=seed, guide="product" if with_product else "plain",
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

    def run(self, photo: Image.Image, key=None, instructions="", attempts=3, progress=print):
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
        if min(photo.size) < 600:
            warnings.append(f"The photo is small ({photo.width}x{photo.height}); fine detail may be lost.")
        if confidence < 0.9:
            warnings.append("The garment's outline in the photo is uncertain.")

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
                render = self.renderer.render("inpaint", image, mask, photo, self.embed(job["prompt"]), job["seed"])
                progress(f"Attempt {job['seed'] + 1} of {attempts}: cutting out")
                garment, sure = self.segmenter.garment_mask(render, key)
                mannequin, layer, report = finish(self.base, np.asarray(render), garment, pixels, key,
                                                  region=job["region"], product=product)
                report["confidence"] = round(sure, 3)
                candidates.append(dict(seed=job["seed"], guide=job["guide"], render=render, mannequin=mannequin,
                                       layer=layer, report=report, seconds=round(time.time() - t, 1)))

        progress("Checking the results")
        similarity = (self.similarity.compare(photo, [c["layer"] for c in candidates])
                      if self.similarity else [None] * len(candidates))
        for c, s in zip(candidates, similarity):
            c["checks"] = checks(self.base, c["layer"], c["report"], key, s)
            if key in PLACED:  # the product photo itself: these checks do not apply
                c["checks"] = {k: v for k, v in c["checks"].items() if k in ("product_similarity",)}
            c["flags"] = flags(c["checks"]) + ([] if c["report"].get("overlay_max_diff", 0) == 0 else ["overlay"])
            c["penalty"] = penalty(c["checks"])
        best = min(candidates, key=lambda c: c["penalty"])
        status = "needs_review" if best["flags"] or warnings else "pass"
        notes += warnings + [f"Check failed: {f.replace('_', ' ')}" for f in best["flags"]]
        return dict(key=key, label=CATEGORIES[key].label, candidates=candidates, best=best, status=status,
                    notes=notes, seconds=round(time.time() - started, 1))


def preview(base, photo, best) -> Image.Image:
    """Product | mannequin result | transparent on a checkerboard | overlay check on dark."""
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
    dark = Image.new("RGBA", layer.size, (28, 28, 28, 255))
    tiles = [photo.convert("RGB"), Image.fromarray(best["mannequin"]).crop(box),
             Image.alpha_composite(board, layer).convert("RGB").crop(box),
             Image.alpha_composite(dark, layer).convert("RGB").crop(box)]
    h = 600
    tiles = [t.resize((round(t.width * h / t.height), h), Image.LANCZOS) for t in tiles]
    sheet = Image.new("RGB", (sum(t.width for t in tiles) + 30 * (len(tiles) - 1), h), "white")
    x = 0
    for t in tiles:
        sheet.paste(t, (x, 0))
        x += t.width + 30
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
                       overlay_identical=c["report"].get("overlay_max_diff") == 0)
                  for c in result["candidates"]])
    (folder / f"{name}_report.json").write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")
    return report
