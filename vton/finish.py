"""From one render and its garment mask to the two final images."""
import cv2
import numpy as np

from .categories import CATEGORIES, LOWER, WAIST, edit_mask, body_mask, model_inputs
from .colour import match_colour
from .compose import alignment_report, build_outputs
from .cutout import add_accessories, complete_shape, soft_alpha, to_lab, to_native
from .quality import old_clothes


def measure_drift(reference: np.ndarray, render: np.ndarray, fixed: np.ndarray):
    """Affine drift of the parts that should not move. Returns (matrix, largest shift in px)."""
    ref, img = (cv2.cvtColor(v, cv2.COLOR_RGB2GRAY) for v in (reference, render))
    warp = np.eye(2, 3, dtype=np.float32)
    try:
        _, warp = cv2.findTransformECC(ref, img, warp, cv2.MOTION_AFFINE,
                                       (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-6), fixed, 5)
    except cv2.error:
        return None, float("inf")
    h, w = ref.shape
    corners = np.array([[0, 0, 1], [w, 0, 1], [0, h, 1], [w, h, 1.0]]).T
    return warp, float(np.abs(warp @ corners - corners[:2]).max())


def side_gaps(shape: np.ndarray, body: np.ndarray, limit: int, min_rows: int):
    """Narrow strips of mannequin showing beside the garment, e.g. an arm wider than its sleeve.

    Returns a list of (row, edge column, direction, width, garment width on that row).
    """
    found = []
    h, w = shape.shape
    for y in range(h):
        steps = np.flatnonzero(np.diff(np.concatenate([[0], shape[y].astype(np.int8), [0]])))
        for a, b in zip(steps[::2], steps[1::2]):  # garment covers a..b-1
            for edge, way in ((a - 1, -1), (b, 1)):
                n = 0
                while n <= limit and 0 <= edge + way * n < w and body[y, edge + way * n] and not shape[y, edge + way * n]:
                    n += 1
                if 0 < n <= limit and 0 <= edge + way * n < w and not shape[y, edge + way * n]:
                    found.append((y, edge, way, n, b - a))
    strips = np.zeros((h, w), np.uint8)
    for y, edge, way, n, _ in found:
        lo, hi = sorted((edge, edge + way * (n - 1)))
        strips[y, lo:hi + 1] = 1
    _, labels, stats, _ = cv2.connectedComponentsWithStats(strips, connectivity=8)
    # beside a slanted hem the garment ends just below, so that is not a gap
    votes = {}
    for y, edge, way, _, _ in found:
        near = 2 * min_rows  # sleeves slant, so look a little to each side
        goes_on = y + near < h and shape[y + near, max(0, edge - near):edge + near].any()
        votes.setdefault(labels[y, edge], []).append(goes_on)
    real = {i for i, v in votes.items() if stats[i, cv2.CC_STAT_HEIGHT] >= min_rows and np.mean(v) > 0.4}
    return [f for f in found if labels[f[0], f[1]] in real]


# How to cover strips of mannequin beside the garment, in mannequin px:
# widest strip, shortest strip, and how far along the edge one correction spreads.
SIDES = dict(limit=14, min_rows=12, spread=5)
SOCKS = dict(limit=5, min_rows=8, spread=8)  # small, because the floor shadow looks like part of the foot
BELT = dict(limit=26, min_rows=3, spread=40)  # both ends move as one piece


def cover_side_gaps(render, shape, body, scale, limit, min_rows, spread, only=None):
    """Ease the garment outwards by a few pixels where the mannequin shows beside it."""
    limit, min_rows = round(limit * scale), round(min_rows * scale)
    h, w = shape.shape
    ys, xs = np.mgrid[:h, :w].astype(np.float32)
    for _ in range(2):
        gaps = [g for g in side_gaps(shape, body, limit, min_rows) if only in (None, g[2])]
        if not gaps:
            break
        move = np.zeros((h, w), np.float32)
        for y, edge, way, n, width in gaps:
            reach = max(8, min(60 * scale / 1.5, 0.7 * width))
            inward = (edge + way * n - np.arange(w)) * way  # distance from the new edge, into the garment
            pull = np.clip(1 - inward / (reach + n), 0, 1) * (inward > -3 * limit)
            row = way * (n + 1.5) * pull
            move[y] = np.where(np.abs(row) > np.abs(move[y]), row, move[y])
        size = 2 * round(spread * scale) + 1
        column = np.ones((size, 1), np.uint8)
        move = cv2.dilate(np.maximum(move, 0), column) - cv2.dilate(np.maximum(-move, 0), column)
        move = cv2.blur(move, (1, size))
        render = cv2.remap(render, xs - move, ys, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        shape = cv2.remap(shape.astype(np.float32), xs - move, ys, cv2.INTER_LINEAR)
        shape = cv2.GaussianBlur(shape, (0, 0), 2) > 0.5
    return render, shape


def cover_gaps(render, shape, body, scale, key):
    """Cover strips at the sides, and for tops also along the shoulders."""
    if key in ("cap", "beanie"):  # these end on bare mannequin, so there is nothing to cover
        return render, shape
    style = {"belt": BELT, "socks": SOCKS}.get(key, SIDES)
    render, shape = cover_side_gaps(render, shape, body, scale, **style)
    if key == "belt":  # moved as one piece, so trim the ends to the waist
        waist = cv2.dilate(body.astype(np.uint8), np.ones((1, 2 * round(scale) + 1), np.uint8))
        shape = shape & (cv2.GaussianBlur(waist.astype(np.float32), (0, 0), 3 * scale) > 0.5)
        # the sheen at the rolled edge is garment, not backdrop: continue the leather up to the end
        sound = cv2.erode(shape.astype(np.uint8), np.ones((1, 2 * round(5 * scale) + 1), np.uint8),
                          borderType=cv2.BORDER_CONSTANT, borderValue=0)
        render = render.copy()
        for y in np.flatnonzero(sound.any(axis=1)):
            cols, good = np.flatnonzero(shape[y]), np.flatnonzero(sound[y])
            for lo, hi, way in ((cols[0], good[0], 1), (good[-1] + 1, cols[-1] + 1, -1)):
                target = np.arange(lo, hi)
                edge = hi if way == 1 else lo - 1
                render[y, target] = render[y, np.clip(2 * edge - target, 0, shape.shape[1] - 1)]  # mirrored
    if key in ("polo", "half_zip", "hoodie"):  # turned on its side, "left" is up
        render, shape = cover_side_gaps(np.ascontiguousarray(render.transpose(1, 0, 2)), shape.T, body.T, scale,
                                        **SIDES, only=-1)
        render, shape = np.ascontiguousarray(render.transpose(1, 0, 2)), np.ascontiguousarray(shape.T)
    return render, shape


def drop_background_specks(alpha, colour, background, largest=150, backdrop=None):
    """Remove bits of pale backdrop caught in tight corners such as the underarm.

    Over the original backdrop they are cleared. Over the mannequin, clearing them would
    show its old clothes, so they take the colour of the fabric next to them.
    """
    lab = to_lab(np.round(colour * 255))
    fabric = np.median(lab[alpha > 0.99], axis=0)
    if fabric[0] > 60 and np.hypot(*fabric[1:]) < 14:
        return alpha, colour  # a pale garment cannot be told apart by colour
    way = (lab[..., 0] - fabric[0]) / max(90 - fabric[0], 1)  # 0 fabric, 1 backdrop
    near = cv2.dilate(background.astype(np.uint8), np.ones((41, 41), np.uint8)) > 0
    pale = (way > 0.25) & (np.hypot(lab[..., 1], lab[..., 2]) < 14) & near & (alpha > 0)
    # Leftover backdrop lies over the photo's backdrop or has its warm tint; a neutral highlight on the fabric
    # (for example the folded end of a waistband) has neither and is kept
    under = to_lab(backdrop) if backdrop is not None else None
    tint = np.median(under[background][:, 1:], axis=0) if under is not None and background.any() else None
    clear = cv2.dilate((alpha < 0.5).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    n, labels, stats, _ = cv2.connectedComponentsWithStats(pale.astype(np.uint8), connectivity=8)
    specks = np.zeros_like(pale)
    for i in range(1, n):
        part = labels == i
        strong = part & (way > 0.5) & (alpha > 0.3)
        if (stats[i, cv2.CC_STAT_AREA] <= largest and strong.any() and (part & clear).any()
                and (under is None or np.median(under[strong][:, 0]) > 80
                     or np.linalg.norm(np.median(lab[strong][:, 1:], axis=0) - tint) < 1.5)):
            specks |= part
    if not specks.any():
        return alpha, colour
    ring = cv2.dilate(specks.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    specks |= ring & (way > 0.06) & (alpha > 0)  # pixels where backdrop and fabric are mixed
    alpha, colour = np.where(specks & background, alpha * np.clip(1 - way, 0, 1), alpha), colour.copy()
    source = (alpha > 0.9) & ~(cv2.dilate(specks.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
    _, index = cv2.distanceTransformWithLabels((~source).astype(np.uint8), cv2.DIST_L2, 5,
                                               labelType=cv2.DIST_LABEL_PIXEL)
    nearest = np.zeros((index.max() + 1, 3))
    nearest[index[source]] = colour[source]
    colour[specks] = nearest[index[specks]]
    return alpha, colour


TUCK_ROWS = 28  # how far above the waistband the model's tucked shirt is kept


def tuck_strip(base: np.ndarray, render: np.ndarray, alpha: np.ndarray, allowed: np.ndarray):
    """Keep the shirt the model tucked into the waistband, in a strip just above the band.

    The supplied mannequin wears a loose, untucked shirt; legwear on top of it otherwise looks as if the shirt
    was cut off with scissors. Only rows above the band, across the band's width, fading out upwards and
    sideways, are taken from the render, colour-matched to the original shirt. Returns (base, pixels changed).
    """
    solid = alpha > 127
    band_rows = solid[WAIST - 30:WAIST + 50]
    cols = np.flatnonzero(band_rows.any(axis=0))
    if len(cols) < 50:
        return base, 0
    h, w = alpha.shape
    top = np.full(w, -1)
    for c in cols:
        top[c] = WAIST - 30 + np.flatnonzero(band_rows[:, c])[0]
    known = np.flatnonzero(top >= 0)
    margin = 14
    xs = np.arange(max(0, cols.min() - margin), min(w, cols.max() + margin + 1))
    tops = np.interp(xs, known, top[known])  # carry the band top past its ends
    tops = cv2.GaussianBlur(tops.reshape(1, -1).astype(np.float32), (0, 0), 3).ravel()
    weight = np.zeros((h, w), np.float32)
    ys = np.arange(h)[:, None]
    rise = np.clip((ys - (tops[None, :] - TUCK_ROWS)) / (TUCK_ROWS - 6), 0, 1)
    rise = rise * rise * (3 - 2 * rise)
    rise[ys >= np.ceil(tops[None, :]) + 2] = 0  # rows below the band top stay as they are (the band covers them)
    side = np.clip(np.minimum(xs - (cols.min() - margin), (cols.max() + margin) - xs) / margin, 0, 1)
    weight[:, xs] = rise * side[None, :]
    weight *= cv2.GaussianBlur(allowed.astype(np.float32), (0, 0), 3)  # only where the model drew
    if weight.max() == 0:
        return base, 0
    # The model's shirt and backdrop may each be a shade off: match each to the photo separately
    lab = to_lab(render)
    # Take only shirt, or backdrop beside the body: never bare mannequin, which would open a gap above the band
    usable = ((lab[..., 0] < 62) & (np.abs(lab[..., 1]) < 8)) | ((body_mask(base) == 0) & (lab[..., 0] >= 68))
    usable = cv2.morphologyEx(usable.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(np.float32)
    weight *= cv2.GaussianBlur(usable, (0, 0), 1.0)
    strip = weight > 0.05
    backdrop = (body_mask(base) == 0) & strip & (lab[..., 0] > 75)
    shirt = old_clothes(base) & strip & (lab[..., 0] < 62)
    fixed = render.astype(np.float32)
    for part, near in ((shirt, lab[..., 0] < 68), (backdrop, lab[..., 0] >= 68)):
        if part.sum() > 100:
            gain = np.median(base[part].astype(float), axis=0) / np.maximum(np.median(render[part].astype(float), axis=0), 1)
            fixed[near & strip] *= np.clip(gain, 0.85, 1.15)
    # Where the outline itself moves (shirt in one, backdrop in the other), switch cleanly: a half blend shows a ghost
    moved = strip & ((body_mask(base) > 0) != (lab[..., 0] < 68))
    moved = cv2.dilate(moved.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    weight = np.where(moved, (weight > 0.5).astype(np.float32), weight)
    weight = np.where(moved, cv2.GaussianBlur(weight, (0, 0), 0.8), weight)
    blend = base * (1 - weight[..., None]) + np.clip(fixed, 0, 255) * weight[..., None]
    out = np.round(blend).astype(np.uint8)
    return out, int((np.abs(out.astype(int) - base.astype(int)).max(axis=2) > 2).sum())


def finish(base: np.ndarray, render: np.ndarray, mask: np.ndarray, photo: np.ndarray, key: str,
           region=None, product=None):
    """Return (mannequin RGB, transparent RGBA, report), both at the mannequin's native size.

    region: full-size mask of where the model could draw (default: the category's region).
    product: the product's mask in its photo, for colour matching (default: found by colour).
    """
    x0, y0, x1, y1 = CATEGORIES[key].crop
    reference, drawn = (np.asarray(v) for v in model_inputs(base, key, region=region))
    allowed = drawn > 0
    size = render.shape[1::-1]

    fixed = cv2.erode((~allowed).astype(np.uint8), np.ones((25, 25), np.uint8))
    warp, shift = measure_drift(reference, render, fixed)
    scale = (x1 - x0) / render.shape[1]
    if warp is not None and 0.3 < shift * scale < 4:
        flags = cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP
        render = cv2.warpAffine(render, warp, size, flags=flags, borderMode=cv2.BORDER_REPLICATE)
        mask = cv2.warpAffine(mask.astype(np.uint8), warp, size, flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP) > 0

    tucked = cv2.resize(render, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA)  # drift already corrected
    body = cv2.resize(body_mask(base)[y0:y1, x0:x1], size, interpolation=cv2.INTER_NEAREST) > 0
    mask = add_accessories(render, reference, mask, allowed, metal=key == "belt")
    shape = complete_shape(render, mask, allowed, ~body)
    render, shape = cover_gaps(render, shape, body, 1 / scale, key)
    shape &= allowed
    alpha, colour = soft_alpha(render, shape)
    alpha, colour = to_native(alpha, colour, (x1 - x0, y1 - y0))
    alpha, colour = drop_background_specks(alpha, colour, body_mask(base)[y0:y1, x0:x1] == 0,
                                           backdrop=base[y0:y1, x0:x1])
    colour, report = match_colour(colour, alpha > 0.99, photo, product)

    full_colour = np.zeros_like(base)
    full_alpha = np.zeros(base.shape[:2], np.uint8)
    full_colour[y0:y1, x0:x1] = np.round(colour * 255)
    full_alpha[y0:y1, x0:x1] = np.round(alpha * 255)
    region = edit_mask(base, key) if region is None else region
    full_alpha[region == 0] = 0
    shown, changed = base, 0
    if key in LOWER:
        full_render = base.copy()
        full_render[y0:y1, x0:x1] = tucked
        shown, changed = tuck_strip(base, full_render, full_alpha, region > 0)
    mannequin, layer = build_outputs(shown, full_colour, full_alpha)
    left = [] if key in ("socks", "cap", "beanie") else side_gaps(full_alpha > 127, body_mask(base) > 0, 14, 12)
    report["side_gap_px"] = max((g[3] for g in left), default=0)
    report["drift_px"] = round(shift * scale, 2)
    report.update(alignment_report(shown, mannequin, layer))
    report["shirt_tuck_px"] = changed  # shirt pixels taken from the render above the waistband (0: mannequin untouched)
    return mannequin, layer, report
