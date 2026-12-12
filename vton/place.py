"""Use the product photo itself: placed on the head for hats, or as a shape guide for legwear.

Product photos in the brief are flat, front-on studio shots. Scaled to the mannequin, legwear lines up with
the waist and ankles almost exactly, and a front view of a cap or beanie is what a front view of the head needs.
"""
import cv2
import numpy as np

from .categories import BASE_SIZE, WAIST, body_mask, edit_mask
from .compose import alignment_report, build_outputs
from .cutout import soft_alpha

HEAD = dict(top=26, centre=559, width=112)  # measured on the supplied mannequin
ANKLE = 1262
PLACED = ("cap", "beanie")  # these skip the image model
GUIDED = ("pants", "jogger", "trousers", "shorts")  # these get the product as a shape guide

# share of head width, vertical squash (worn, the knit or crown is pulled sideways), raise above the head
_HATS = {"beanie": (1.12, 0.80, 10), "cap": (1.25, 0.85, 8)}


def cut_out(photo: np.ndarray, mask: np.ndarray):
    """Soft-edged product layer from its studio photo: (alpha 0-1, colour 0-1), cropped to the product."""
    ys, xs = np.nonzero(mask)
    pad = 8
    box = np.s_[max(0, ys.min() - pad):ys.max() + pad + 1, max(0, xs.min() - pad):xs.max() + pad + 1]
    alpha, colour = soft_alpha(photo[box], mask[box])
    return alpha, colour


def _paste(alpha, colour, size, offset, out_shape, bend=0.0):
    """Resize the layer to size (w, h), put its top-left at offset (x, y), optionally arch its bottom edge."""
    w, h = size
    a = cv2.resize(alpha.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA)
    c = cv2.resize((colour * alpha[..., None]).astype(np.float32), (w, h), interpolation=cv2.INTER_AREA)
    if bend:  # lift the middle of the bottom edge, as a round head seen from below does
        ys, xs = np.mgrid[:h, :w].astype(np.float32)
        lift = bend * (1 - ((xs - w / 2) / (w / 2)) ** 2) * (ys / h) ** 2
        a = cv2.remap(a, xs, ys + lift, cv2.INTER_LINEAR, borderValue=0)
        c = cv2.remap(c, xs, ys + lift, cv2.INTER_LINEAR, borderValue=0)
    big_a = np.zeros(out_shape[:2], np.float32)
    big_c = np.zeros((*out_shape[:2], 3), np.float32)
    x, y = offset
    big_a[y:y + h, x:x + w] = a[:out_shape[0] - y, :out_shape[1] - x]
    big_c[y:y + h, x:x + w] = c[:out_shape[0] - y, :out_shape[1] - x]
    colour = np.where(big_a[..., None] > 1e-3, big_c / np.maximum(big_a, 1e-3)[..., None], 0)
    return np.clip((big_a - 0.04) / 0.92, 0, 1), np.clip(colour, 0, 1)


def place_hat(base: np.ndarray, photo: np.ndarray, mask: np.ndarray, key: str):
    """Put the product photo itself on the head. Returns (mannequin RGB, transparent RGBA, report)."""
    alpha, colour = cut_out(photo, mask)
    share, squash, raise_px = _HATS[key]
    w = round(HEAD["width"] * share)
    h = round(w * alpha.shape[0] / alpha.shape[1] * squash)
    x, y = HEAD["centre"] - w // 2, HEAD["top"] - raise_px
    alpha, colour = _paste(alpha, colour, (w, h), (x, y), base.shape, bend=3 if key == "beanie" else 0)
    mannequin, layer = build_outputs(base, np.round(colour * 255).astype(np.uint8),
                                     np.round(alpha * 255).astype(np.uint8))
    report = dict(method="product photo placed on the head", colour_error=0.0, side_gap_px=0, drift_px=0.0)
    report.update(alignment_report(base, mannequin, layer))
    return mannequin, layer, report


def _torso_span(base: np.ndarray, row: int):
    """Left and right edge of the shirt on one row (arms hang close to the hips, so use the shirt's colour)."""
    lab = cv2.cvtColor(base.astype(np.float32) / 255, cv2.COLOR_RGB2Lab)
    shirt = (lab[row, :, 0] < 60) & (np.abs(lab[row, :, 1]) < 6)
    centre = BASE_SIZE[0] // 2
    left = right = centre
    while left > 0 and shirt[left - 1]:
        left -= 1
    while right < len(shirt) - 1 and shirt[right + 1]:
        right += 1
    return left, right


def legwear_guide(base: np.ndarray, photo: np.ndarray, mask: np.ndarray, narrow=None):
    """The product photo scaled to the waist: a layer (alpha, colour) at the mannequin's full size."""
    alpha, colour = cut_out(photo, mask)
    solid = alpha > 0.5
    top_rows = np.flatnonzero(solid.any(axis=1))[:max(3, solid.shape[0] // 40)]
    cols = np.flatnonzero(solid[top_rows].any(axis=0))
    product_waist = cols.max() - cols.min() + 1
    left, right = _torso_span(base, WAIST - 10)
    scale = (right - left + 1 + 10) / product_waist
    w, h = round(alpha.shape[1] * scale), round(alpha.shape[0] * scale)
    top = np.flatnonzero(solid.any(axis=1))[0] * scale
    y = round(WAIST - 2 - top)
    if y + h > ANKLE + 12:  # long legs end at the ankles
        h = ANKLE + 12 - y
    x = round((left + right) / 2 - (cols.min() + cols.max()) / 2 * scale)
    alpha, colour = _paste(alpha, colour, (w, h), (x, y), base.shape)
    from .quality import old_clothes
    alpha, colour = _follow_legs(alpha, colour, _legs(base), narrow, old_clothes(base))
    return _hide_inner_back(alpha), colour


INNER_BACK = 8  # px: how deep the inside of the back waistband shows at the centre of a flat-laid product


def _hide_inner_back(alpha):
    """A flat-laid product shows the inside of its back waistband above the front one; worn, the body fills it.

    Clear a thin curved strip at the top centre, so the shirt shows there and the model tucks it in.
    """
    solid = alpha > 0.5
    cols = np.flatnonzero(solid[WAIST - 20:WAIST + 40].any(axis=0))
    if len(cols) < 50:
        return alpha
    centre, half = (cols.min() + cols.max()) / 2, (cols.max() - cols.min()) / 2
    out = alpha.copy()
    rows = np.arange(alpha.shape[0], dtype=np.float32)
    for c in cols:
        top = np.flatnonzero(solid[:, c])[0]
        dip = INNER_BACK * max(0.0, 1 - ((c - centre) / (half * 0.8)) ** 2)
        if dip > 0.5:
            out[:, c] *= np.clip((rows - top - dip + 1) / 2, 0, 1) * (rows < top + dip + 2) + (rows >= top + dip + 2)
    return out


def _legs(base: np.ndarray) -> np.ndarray:
    """The mannequin's legs with the gap between them open (the body outline closes it at the floor)."""
    blur = cv2.GaussianBlur(base, (5, 5), 0).astype(np.float32)
    backdrop = np.median(np.concatenate([blur[:, :40], blur[:, -40:]], axis=1), axis=1)
    legs = (np.linalg.norm(blur - backdrop[:, None], axis=2) > 14).astype(np.uint8)
    return cv2.morphologyEx(legs, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)) > 0


def _segments(row: np.ndarray, lo: int, hi: int):
    steps = np.flatnonzero(np.diff(np.concatenate([[0], row[lo:hi].astype(np.int8), [0]])))
    return [(a + lo, b + lo) for a, b in zip(steps[::2], steps[1::2]) if b - a > 6]


# Worn, a trouser leg wraps round the leg, so from the front it looks narrower than laid flat
# (a flat tube shows half its circumference, a round one its diameter, about 0.64 of that). Leg tops
# and the waist already fit the body, so the legs are narrowed by less than that, and never below the
# mannequin's own leg plus a little ease.
LEG_NARROW = (0.82, 0.74)  # attempt 1, attempt 2
LEG_EASE = 8  # px each side
HIP_ROWS = 60  # px below the crotch where the straight hip line meets the narrowed thigh


def _edges(row: np.ndarray, centre: int):
    """Outer-left, inner-left, inner-right, outer-right edge of the product on one row (inner = centre if joined)."""
    xs = np.flatnonzero(row)
    if len(xs) < 20:
        return None
    legs = _segments(row, centre - 260, centre + 260)
    if len(legs) == 2:
        return np.array([legs[0][0], legs[0][1], legs[1][0], legs[1][1]], np.float32)
    return np.array([xs.min(), centre - 0.5, centre + 0.5, xs.max()], np.float32)


def _follow_legs(alpha, colour, body, narrow=None, shorts=None):
    """Flat-laid legs splay outwards and look boxy. Row by row, move each leg onto the mannequin's leg and narrow
    it to a worn width; above the crotch, run the hip in a straight line from the waist to the narrowed thigh,
    never inside the mannequin's own shorts (shorts: mask of the clothes it wears)."""
    narrow = LEG_NARROW[0] if narrow is None else narrow
    h, w = alpha.shape
    centre = BASE_SIZE[0] // 2
    solid = alpha > 0.5
    rows = np.flatnonzero(solid.any(axis=1))
    have = np.full((h, 4), np.nan, np.float32)  # product edges
    want = np.full((h, 4), np.nan, np.float32)  # edges worn, where both legs are found
    for y in rows:
        edges = _edges(solid[y], centre)
        if edges is None:
            continue
        have[y] = edges
        own = _segments(body[y], centre - 170, centre + 170)
        if edges[1] < centre - 1 and len(own) == 2:  # two legs, on the product and on the mannequin
            for i, (a, b) in enumerate((edges[:2], edges[2:])):
                width, leg = b - a, own[i][1] - own[i][0]
                half = min(width, max(width * narrow, leg + 2 * LEG_EASE)) / 2
                want[y, 2 * i:2 * i + 2] = np.mean(own[i]) - half, np.mean(own[i]) + half
    known = np.flatnonzero(~np.isnan(want[:, 0]))
    if len(known) < 10:
        return alpha, colour
    crotch, ys = known[0], np.arange(h)
    found = np.flatnonzero(~np.isnan(have[:, 0]))
    for i in range(4):
        have[:, i] = np.interp(ys, found, have[found, i])
        want[:, i] = np.interp(ys, known, want[known, i])
    top = found[0]
    reach = min(crotch + HIP_ROWS, known[-1])
    for y in range(top, crotch):  # the hip: a straight line from the waist to the thigh below the crotch
        f = (y - top) / max(reach - top, 1)
        want[y, 0] = have[top, 0] + f * (want[reach, 0] - have[top, 0])
        want[y, 3] = have[top, 3] + f * (want[reach, 3] - have[top, 3])
        want[y, 1:3] = have[y, 1:3]
        if shorts is not None and shorts[y].any():  # never inside the clothes the mannequin wears
            xs = np.flatnonzero(shorts[y])
            want[y, 0] = min(want[y, 0], xs.min() - LEG_EASE)
            want[y, 3] = max(want[y, 3], xs.max() + LEG_EASE)
    want[:, 0] = np.maximum(want[:, 0], have[:, 0])  # never wider than the product
    want[:, 3] = np.minimum(want[:, 3], have[:, 3])
    inner = np.clip((ys - crotch) / 80, 0, 1)[:, None]  # inner edges follow the legs gradually
    want[:, 1:3] = have[:, 1:3] + inner * (want[:, 1:3] - have[:, 1:3])
    want[:top] = have[:top]
    for i in range(4):
        want[:, i] = cv2.GaussianBlur(want[:, i].reshape(-1, 1), (1, 0), sigmaX=0.1, sigmaY=6).ravel()
    want[:, 1] = np.minimum(want[:, 1], want[:, 2] - 1)
    map_x = np.empty((h, w), np.float32)
    xs = np.arange(w, dtype=np.float32)
    for y in range(h):
        d, s = want[y], have[y]
        knots = np.concatenate([[d[0] - 1000], d, [d[3] + 1000]])
        source = np.concatenate([[s[0] - 1000], s, [s[3] + 1000]])
        map_x[y] = np.interp(xs, knots, source)
    map_y = np.repeat(ys.astype(np.float32)[:, None], w, axis=1)
    alpha = cv2.remap(alpha, map_x, map_y, cv2.INTER_LINEAR, borderValue=0)
    colour = cv2.remap(colour.astype(np.float32), map_x, map_y, cv2.INTER_LINEAR, borderValue=0)
    return alpha, colour


def guided_region(base: np.ndarray, key: str, guide_alpha=None) -> np.ndarray:
    """Where the model may draw: the usual region, widened to hold the placed product."""
    region = edit_mask(base, key)
    if guide_alpha is not None:
        extra = cv2.dilate((guide_alpha > 0.1).astype(np.uint8), np.ones((25, 25), np.uint8))
        extra[:WAIST - 8] = 0
        region = np.maximum(region, extra * 255 * (body_mask(base) | extra))
    return region
