"""Match the rendered garment's colour to the product photo."""
import cv2
import numpy as np

from .cutout import to_lab


def _to_linear(rgb):
    return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)


def _to_srgb(lin):
    lin = np.clip(lin, 0, 1)
    return np.where(lin <= 0.0031308, lin * 12.92, 1.055 * lin ** (1 / 2.4) - 0.055)


def product_mask(photo: np.ndarray) -> np.ndarray:
    """The garment in a plain studio photo, well inside its edges and shadows."""
    lab = to_lab(cv2.GaussianBlur(photo, (5, 5), 0))
    edge = max(4, photo.shape[0] // 40)
    border = np.concatenate([lab[:edge].reshape(-1, 3), lab[-edge:].reshape(-1, 3),
                             lab[:, :edge].reshape(-1, 3), lab[:, -edge:].reshape(-1, 3)])
    plain = np.median(border, axis=0)
    diff = np.linalg.norm((lab - plain) * [0.7, 1, 1], axis=2)
    noise = float(np.percentile(np.linalg.norm((border - plain) * [0.7, 1, 1], axis=1), 99))
    diff8 = np.clip(diff * 4, 0, 255).astype(np.uint8)
    level, _ = cv2.threshold(diff8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # for a pale product the automatic level can fall between product and shadow
    level = min(level, 4 * max(5.0, 4 * noise))
    mask = (diff8 > level).astype(np.uint8)
    core = cv2.erode(mask, np.ones((9, 9), np.uint8))
    return (core if core.sum() > 0.2 * mask.sum() else mask) > 0


def match_colour(colour: np.ndarray, solid: np.ndarray, photo: np.ndarray, product=None):
    """Scale light reflected by the fabric so its typical colour equals the product's.

    Working in linear light keeps folds and texture natural. Pixels unlike the fabric,
    such as metal zips, keep their own colour. Returns (colour, report).
    """
    lab = to_lab(np.round(colour * 255))
    if product is not None:  # stay clear of its edges
        product = cv2.erode(product.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    target_px = photo[product if product is not None and product.sum() > 500 else product_mask(photo)] / 255.0
    target_lab = np.median(to_lab(np.round(target_px * 255).astype(np.uint8)[None])[0], axis=0)
    source_lab = np.median(lab[solid], axis=0)
    before = float(np.linalg.norm(target_lab - source_lab))

    target, source = (np.median(_to_linear(v), axis=0) for v in (target_px, colour[solid]))
    gain = np.clip(target / np.maximum(source, 1e-3), 0.15, 4)
    hue = np.linalg.norm(lab[..., 1:] - source_lab[1:], axis=2)
    brighter = np.maximum(lab[..., 0] - source_lab[0], 0)
    fabric = np.clip(1.6 - hue / 14, 0, 1) * np.clip(1.6 - brighter / 22, 0, 1)
    fabric = cv2.GaussianBlur(fabric.astype(np.float32), (0, 0), 0.8)[..., None]
    out = _to_srgb(_to_linear(colour) * (fabric * gain + (1 - fabric)))
    after = np.median(to_lab(np.round(out * 255))[solid], axis=0)
    return out, {"colour_error_before": round(before, 1),
                 "colour_error": round(float(np.linalg.norm(target_lab - after)), 1)}
