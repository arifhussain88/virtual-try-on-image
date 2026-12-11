"""Turn a rendered crop into a clean garment layer: shape mask, soft edges, pure colours."""
import cv2
import numpy as np

SOFT_EDGE = 4        # half width of the band where transparency is solved, px in the render
MIN_OPENING = 0.0012  # an enclosed gap larger than this share of the image is a real opening


def to_lab(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(rgb.astype(np.float32) / 255, cv2.COLOR_RGB2Lab)


def _disk(r: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)


def _components(m: np.ndarray):
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=4)
    return [(labels == i, stats[i, cv2.CC_STAT_AREA]) for i in range(1, n)]


def _bare(lab: np.ndarray) -> np.ndarray:
    """Smooth pale pixels: the mannequin's surface or the plain background.

    Zip teeth and pulls can be just as pale, but they are textured or outlined.
    """
    light = lab[..., 0]
    pale = (light > 48) & (np.hypot(lab[..., 1], lab[..., 2]) < 12)
    mean = cv2.blur(light, (5, 5))
    spread = np.sqrt(np.maximum(cv2.blur(light * light, (5, 5)) - mean * mean, 0))
    smooth = (pale & (spread < 2.5)).astype(np.uint8)
    smooth = cv2.morphologyEx(smooth, cv2.MORPH_OPEN, _disk(1))
    cream = (light > 88) & (lab[..., 2] > 1.5) & (lab[..., 2] < 10) & (np.abs(lab[..., 1]) < 5)
    cream = cv2.morphologyEx(cream.astype(np.uint8), cv2.MORPH_OPEN, _disk(1)) > 0  # background in tight corners
    return ((cv2.dilate(smooth, _disk(3)) > 0) & pale) | cream


def _old_clothes(lab: np.ndarray) -> np.ndarray:
    return (np.abs(lab - np.array([38, 1.5, -7])) < [8, 4, 6]).all(axis=2)


def add_accessories(render, reference, mask, allowed, metal=False):
    """Add parts that stick out over the mannequin's clothes, such as a tied cord or a belt buckle.

    They are found by comparing with the mannequin's own photo: they are new, they touch the garment,
    and they have its colour (or, for belts, shine brighter than the clothes behind them).
    """
    lab, before = (to_lab(cv2.GaussianBlur(v, (3, 3), 0)) for v in (render, reference))
    mask = mask.astype(bool) & allowed
    garment = np.median(lab[mask], axis=0)
    over_clothes = cv2.dilate(_old_clothes(before).astype(np.uint8), _disk(6)) > 0
    new = (np.linalg.norm(lab - before, axis=2) > 12) & over_clothes & allowed & ~mask
    like_garment = (np.linalg.norm(lab[..., 1:] - garment[1:], axis=2) < 5) & (np.abs(lab[..., 0] - garment[0]) < 30)
    if np.linalg.norm(garment[1:] - [1.5, -7]) < 6:  # fabric as grey as the old clothes: cannot be told apart
        like_garment[:] = False
    part = new & (like_garment | (metal & (lab[..., 0] > before[..., 0] + 12)))
    part = cv2.morphologyEx(part.astype(np.uint8), cv2.MORPH_CLOSE, _disk(2)) > 0
    part = cv2.morphologyEx(part.astype(np.uint8), cv2.MORPH_OPEN, _disk(1)) > 0
    touching = cv2.dilate(mask.astype(np.uint8), _disk(4)) > 0
    for comp, area in _components(part & allowed):
        if 60 < area < 0.25 * mask.sum() and (comp & touching).any():
            mask = mask | comp
    return mask


def complete_shape(render: np.ndarray, mask: np.ndarray, allowed: np.ndarray,
                   background: np.ndarray) -> np.ndarray:
    """Put back zips, buttons, linings and hems that segmentation left out.

    Anything inside the garment's closed outline belongs to it, except bare mannequin,
    its grey clothes or background that connects to the outside (an open collar) or lies between limbs.

    allowed:      where the model could draw
    background:   where the original photo shows plain background
    """
    lab = to_lab(cv2.GaussianBlur(render, (3, 3), 0))
    mask = mask.astype(bool) & allowed
    mask = np.any([c for c, a in _components(mask) if a > 0.02 * mask.sum()] or [mask], axis=0)
    kinds = (_bare(lab), _old_clothes(lab))

    pad = 40
    closed = cv2.morphologyEx(np.pad(mask.astype(np.uint8), pad), cv2.MORPH_CLOSE, _disk(10))[pad:-pad, pad:-pad]
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    outline = np.zeros_like(closed)
    cv2.drawContours(outline, contours, -1, 1, cv2.FILLED)
    outline = outline > 0
    missing = outline & ~mask & allowed

    opening = np.zeros_like(mask)
    for kind in kinds:
        for comp, area in _components(kind & ~mask):
            if not (comp & missing).any():
                continue
            reaches_out = (comp & ~outline).sum() > 20
            between_limbs = area > 60 and (comp & background).sum() > 0.5 * area
            if reaches_out or between_limbs or area > MIN_OPENING * mask.size:
                opening |= comp
    added = missing & ~opening
    pale = (lab[..., 0] > 60) & (np.hypot(lab[..., 1], lab[..., 2]) < 12)
    for comp, area in _components(added):  # specks of background in tight corners
        if area < 200 and pale[comp].mean() > 0.4:
            added &= ~comp
    full = mask | added
    for comp, area in _components(~full):
        if area < 60 and pale[comp].mean() < 0.4:
            full |= comp
    smooth = cv2.GaussianBlur(full.astype(np.float32), (0, 0), 1.5) > 0.5  # remove pixel-level jitter
    return np.any([c for c, a in _components(smooth) if a > 0.02 * smooth.sum()] or [smooth], axis=0)


def soft_alpha(render: np.ndarray, shape: np.ndarray):
    """Solve transparency and pure garment colour in a thin band along the edge."""
    from pymatting import estimate_alpha_cf, estimate_foreground_ml

    inside = cv2.erode(shape.astype(np.uint8), _disk(SOFT_EDGE)) > 0
    near = cv2.dilate(shape.astype(np.uint8), _disk(SOFT_EDGE)) > 0
    trimap = np.where(inside, 1.0, np.where(near, 0.5, 0.0))
    ys, xs = np.nonzero(near)
    box = np.s_[max(0, ys.min() - 16):ys.max() + 17, max(0, xs.min() - 16):xs.max() + 17]
    image = render[box].astype(np.float64) / 255
    a = np.clip(estimate_alpha_cf(image, trimap[box]), 0, 1)
    fg = estimate_foreground_ml(image, a)
    # keep the solved edge position, but drop pixel noise from the fabric's texture
    a = np.clip((cv2.GaussianBlur(a, (0, 0), 1.6) - 0.5) * 2 + 0.5, 0, 1)
    alpha, colour = np.zeros(shape.shape), render.astype(np.float64) / 255
    alpha[box], colour[box] = a, fg
    return alpha, np.clip(colour, 0, 1)


def to_native(alpha: np.ndarray, colour: np.ndarray, size):
    """Shrink to the mannequin's scale without mixing background colour into the edge."""
    a = cv2.resize(alpha.astype(np.float32), size, interpolation=cv2.INTER_AREA)
    c = cv2.resize((colour * alpha[..., None]).astype(np.float32), size, interpolation=cv2.INTER_AREA)
    c = np.where(a[..., None] > 1e-3, c / np.maximum(a, 1e-3)[..., None], 0)
    a = np.clip((a - 0.04) / 0.92, 0, 1)  # settle near-solid pixels to fully solid or fully clear
    return a, np.clip(c, 0, 1)
