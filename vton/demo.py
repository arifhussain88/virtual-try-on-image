"""Stand-in models so the page and CLI run on a PC without a GPU (no AI model: a crude paste of the product).

Only for checking the interface and the file handling. Real results need the GPU models (see vton/app.py).
"""
import numpy as np
from PIL import Image

from .categories import model_inputs
from .colour import product_mask


class DemoRenderer:
    """Pastes the product photo into the area the model may draw in.

    Give it the prompt text as embeddings. Legwear attempts guided by the product already show the product,
    placed and narrowed by code (vton.place), so those come back unchanged.
    """

    def render(self, mode, image, mask, photo, embeds, seed, details=()):
        if isinstance(embeds, str) and "already shows" in embeds:
            return image
        region = np.asarray(mask.convert("L")) > 127
        ys, xs = np.nonzero(region)
        if not len(ys):
            return image
        cut = np.asarray(photo.convert("RGB"))
        solid = product_mask(cut)
        py, px = np.nonzero(solid)
        cut, solid = cut[py.min():py.max() + 1, px.min():px.max() + 1], solid[py.min():py.max() + 1, px.min():px.max() + 1]
        size = (xs.max() - xs.min() + 1, ys.max() - ys.min() + 1)
        cut = np.asarray(Image.fromarray(cut).resize(size, Image.LANCZOS))
        solid = np.asarray(Image.fromarray(np.uint8(solid * 255)).resize(size, Image.NEAREST)) > 127
        out = np.asarray(image.convert("RGB")).copy()
        box = out[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        keep = solid & region[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        box[keep] = cut[keep]
        return Image.fromarray(out)


class DemoSegmenter:
    """Finds the garment as whatever changed from the image the model was shown.

    Compared with the cleaned mannequin, not the original one: a garment close to the mannequin's own colour
    (stone shorts on pale thighs) would otherwise count as bare mannequin and leave holes.
    """

    def __init__(self, base):
        self.base = base

    def product_mask(self, photo):
        return product_mask(np.asarray(photo.convert("RGB"))), 0.99

    def garment_mask(self, render, key):
        shown, _ = model_inputs(self.base, key, guide=True)
        diff = np.abs(np.asarray(render, np.int16) - np.asarray(shown, np.int16)).max(axis=2)
        return diff > 3, 0.99
