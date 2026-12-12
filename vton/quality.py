"""Checks on each attempt, used to pick the best one and to flag results for review."""
import cv2
import numpy as np
from scipy.ndimage import median_filter

from .categories import CATEGORIES, LOWER, WAIST, body_mask
from .cutout import to_lab

# A check above its limit flags the result for review; the weights rank attempts against each other.
LIMITS = {
    "segmentation_confidence": (0.95, "min"),   # how sure the garment finder was
    "uncovered_old_clothes_px": (150, "max"),   # grey tee or shorts showing through gaps in the garment
    "missing_garment_px": (150, "max"),         # bare mannequin showing through holes in the garment
    "waist_roughness_px": (3.0, "max"),         # legwear: a ragged or hidden waistband
    "side_gap_px": (3, "max"),                  # strips of mannequin left beside the garment
    "neck_sliver_px": (15, "max"),              # tops: smudged fabric poking into the neck opening
    "drift_px": (1.0, "max"),                   # how far the model moved the mannequin
    "render_colour_error": (30.0, "max"),       # how far off the render's colour was before correction
    "product_similarity": (0.30, "min"),        # CLIP likeness to the product photo; varies by type, so mainly ranks attempts
}
# Likeness to the product weighs most: fidelity is 35% of the brief's score, and every check above it is a defect
WEIGHTS = {"segmentation_confidence": 40, "uncovered_old_clothes_px": 0.02, "missing_garment_px": 0.02,
           "waist_roughness_px": 2.0,
           "side_gap_px": 0.5, "neck_sliver_px": 0,  # flag only: clean attempts keep their ranking
           "drift_px": 2.0, "render_colour_error": 0.2, "product_similarity": 100}


def old_clothes(base: np.ndarray) -> np.ndarray:
    """The grey tee and bike shorts: the large dark areas only, not shading around the hands or arms."""
    lab = to_lab(base)
    dark = ((lab[..., 0] < 62) & (np.abs(lab[..., 1]) < 6) & (body_mask(base) > 0)).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
    keep = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] > 5000]
    return np.isin(labels, keep)


def uncovered_old_clothes(base: np.ndarray, alpha: np.ndarray, key: str) -> int:
    """Grey clothes still showing where the garment should hide them.

    Counted where garment lies on both sides of a pixel (a gap in the garment), and for legwear
    anywhere below the waistband. Grey inside an open collar is allowed.
    """
    solid = alpha > 127
    grey = old_clothes(base) & ~solid
    h, w = solid.shape
    rows = np.arange(h)[:, None]
    cols = np.arange(w)[None, :]
    above = np.maximum.accumulate(solid, axis=0)
    below = np.maximum.accumulate(solid[::-1], axis=0)[::-1]
    left = np.maximum.accumulate(solid, axis=1)
    right = np.maximum.accumulate(solid[:, ::-1], axis=1)[:, ::-1]
    enclosed = (above & below) | (left & right)
    if key in ("polo", "half_zip", "hoodie"):
        enclosed &= rows > 340  # the open collar may show the tee
        lowest = [np.flatnonzero(solid[:, c])[-1] for c in range(480, 640) if solid[:, c].any()]
        if lowest:  # below the hem the shorts are meant to show, even where long sleeves hang beside them
            enclosed &= rows < np.median(lowest) - 2
    if key in LOWER or key == "belt":
        # The shirt above a curved waistband or belt is not a gap: count real holes, and legwear below the band
        outside = np.zeros((h + 2, w + 2), np.uint8)
        filled = (~solid).astype(np.uint8)
        cv2.floodFill(filled, outside, (0, 0), 2)
        enclosed = (filled == 1) | ((left & right) & (rows > WAIST + 14) if key in LOWER else False)
    if key in LOWER:
        top = np.flatnonzero(solid.any(axis=1))
        hem = top.max() if len(top) else 0
        span = solid.any(axis=0)
        enclosed |= (rows > WAIST + 14) & (rows < hem) & span[None, :] & (cols > 0)
    found = grey & enclosed
    found = cv2.morphologyEx(found.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    return int(found.sum())


MIN_HOLE = 9  # px across: thinner slivers at sleeve, sock and hood edges are normal (up to 5 px in the 22 results)


def missing_garment(base: np.ndarray, alpha: np.ndarray) -> int:
    """Bare mannequin showing through holes in the garment, px.

    A bare pixel counts when garment lies above, below, left and right of it, so the gaps between the legs,
    beside the arms and below a hem are not holes. A piece missing right at the garment's outer edge is not seen.
    """
    solid = alpha > 127
    bare = (body_mask(base) > 0) & ~old_clothes(base) & ~solid
    above = np.maximum.accumulate(solid, axis=0)
    below = np.maximum.accumulate(solid[::-1], axis=0)[::-1]
    left = np.maximum.accumulate(solid, axis=1)
    right = np.maximum.accumulate(solid[:, ::-1], axis=1)[:, ::-1]
    holes = (bare & above & below & left & right).astype(np.uint8)
    holes = cv2.morphologyEx(holes, cv2.MORPH_OPEN, np.ones((MIN_HOLE, MIN_HOLE), np.uint8))
    return int(holes.sum())


TOPS = ("polo", "half_zip", "hoodie")
NECK = (180, 360, 460, 660)  # rows and columns of the neck opening on the supplied mannequin
NECK_SLIVER = 11             # px: fabric thinner than this poking into the opening is a smudge, not a collar


def neck_slivers(base: np.ndarray, alpha: np.ndarray, key: str) -> int:
    """Thin slivers of garment poking into the neck opening, px.

    The image model sometimes smears the collar into the opening; the cut-out then follows the smear,
    so both PNGs get a ragged hook of half-coloured fabric. A real collar edge is wide and smooth.
    On the six supplied tops a clean neck measures 0-9 px; the smeared sage half-zip 23 and 68 px.
    """
    if key not in TOPS:
        return 0
    r0, r1, c0, c1 = NECK
    solid = (alpha > 127).astype(np.uint8)
    window = np.zeros_like(solid)
    window[r0:r1, c0:c1] = 1
    tee = old_clothes(base)
    opening = (1 - solid) & tee & window
    near = cv2.dilate(opening.astype(np.uint8), np.ones((25, 25), np.uint8)) > 0
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (NECK_SLIVER, NECK_SLIVER))
    thin = (solid > 0) & ~(cv2.morphologyEx(solid, cv2.MORPH_OPEN, kernel) > 0)
    return int((thin & near & tee).sum())


def waist_roughness(alpha: np.ndarray, key: str) -> float:
    """How far the top edge of legwear strays from a smooth curve, px (belt loops ignored)."""
    if key not in LOWER:
        return 0.0
    solid = alpha > 127
    cols = np.flatnonzero(solid[WAIST - 10:WAIST + 60].any(axis=0))
    if len(cols) < 50:
        return 99.0
    cols = cols[10:-10]  # the rounded corners
    tops = np.array([np.flatnonzero(solid[:, c])[0] for c in cols], float)
    # Compare with a smoothed copy of the same edge: curved or rising corners are fine, tears and notches are not
    smooth = median_filter(tops, size=41, mode="nearest")
    error = np.abs(tops - smooth)
    return float(np.percentile(error, 85))  # tall narrow belt loops stay below this


def checks(base: np.ndarray, layer: np.ndarray, report: dict, key: str, similarity=None) -> dict:
    alpha = layer[..., 3]
    found = {
        "segmentation_confidence": report.get("confidence", 1.0),
        "uncovered_old_clothes_px": uncovered_old_clothes(base, alpha, key),
        "missing_garment_px": missing_garment(base, alpha),
        "waist_roughness_px": round(waist_roughness(alpha, key), 1),
        "side_gap_px": report.get("side_gap_px", 0),
        "neck_sliver_px": neck_slivers(base, alpha, key),
        "drift_px": report.get("drift_px", 0.0),
        "render_colour_error": report.get("colour_error_before", 0.0),
    }
    if similarity is not None:
        found["product_similarity"] = round(similarity, 3)
    return found


def flags(found: dict) -> list:
    out = []
    for name, value in found.items():
        limit, kind = LIMITS[name]
        if (kind == "min" and value < limit) or (kind == "max" and value > limit):
            out.append(name)
    if not found.get("size_matches", True):
        out.append("size")
    return out


def penalty(found: dict) -> float:
    """Lower is better."""
    total = 0.0
    for name, value in found.items():
        limit, kind = LIMITS[name]
        total += WEIGHTS[name] * (max(0.0, 1 - value) if kind == "min" else value)
        if (kind == "min" and value < limit) or (kind == "max" and value > limit):
            total += 10  # any failed check outweighs small differences
    return round(total, 2)


MIN_SIDE_FOR_DETAIL = 600   # px: below this, fine detail such as stitching is not reliable
MIN_DETAIL_RATIO = 0.52     # fine-to-coarse detail; the 22 supplied photos measure 0.56-0.90, blurred or upscaled ones less
MIN_CONTRAST = 8.0          # colour distance between garment and photo background (the ivory cap is 8.7)


def photo_warnings(photo: np.ndarray, mask: np.ndarray, confidence: float) -> list:
    """Reasons the product photo may not carry reliable detail. Any of them sends the result for review."""
    out = []
    h, w = photo.shape[:2]
    if min(h, w) < MIN_SIDE_FOR_DETAIL:
        out.append(f"The photo is small ({w}x{h}); fine detail may be lost.")
    inner = cv2.erode(mask.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    if inner.sum() > 500:
        grey = cv2.cvtColor(photo, cv2.COLOR_RGB2GRAY).astype(np.float32)
        def lost(k):
            soft = cv2.resize(cv2.resize(grey, (w // k, h // k), interpolation=cv2.INTER_AREA), (w, h),
                              interpolation=cv2.INTER_CUBIC)
            return np.abs(grey - soft)[inner].mean()
        if lost(2) / max(lost(4), 1e-3) < MIN_DETAIL_RATIO:
            out.append("The photo looks blurred or enlarged; fine detail may be invented.")
        lab = to_lab(photo)
        outside = ~(cv2.dilate(mask.astype(np.uint8), np.ones((25, 25), np.uint8)) > 0)
        if outside.sum() > 500 and np.linalg.norm(np.median(lab[inner], 0) - np.median(lab[outside], 0)) < MIN_CONTRAST:
            out.append("The garment is close to the background colour; its outline may be inaccurate.")
    if confidence < 0.9:
        out.append("The garment's outline in the photo is uncertain.")
    return out


class Similarity:
    """CLIP image similarity between the result and the product photo."""

    MODEL_ID = "laion/CLIP-ViT-B-32-laion2B-s34B-b79K"

    def __init__(self, device=None):
        import torch
        from transformers import CLIPModel, CLIPProcessor
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = CLIPModel.from_pretrained(self.MODEL_ID).eval().to(self.device)
        self.processor = CLIPProcessor.from_pretrained(self.MODEL_ID)

    def embed(self, images):
        with self.torch.no_grad():
            inputs = self.processor(images=images, return_tensors="pt").to(self.device)
            out = self.model.get_image_features(**inputs)
            out = out if self.torch.is_tensor(out) else out.pooler_output
        return self.torch.nn.functional.normalize(out, dim=-1).cpu().numpy()

    def compare(self, photo, layers) -> list:
        """Similarity of each transparent layer (on white, cropped to the garment) to the product photo."""
        from PIL import Image
        crops = []
        for layer in layers:
            ys, xs = np.nonzero(layer[..., 3] > 20)
            box = layer[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(np.float32)
            a = box[..., 3:] / 255
            crops.append(Image.fromarray(np.uint8(box[..., :3] * a + 255 * (1 - a))))
        vectors = self.embed([photo] + crops)
        return [float(vectors[0] @ v) for v in vectors[1:]]

    def category(self, photo, labels: dict) -> tuple:
        """Best matching category for a product photo: (key, probability)."""
        prompts = [f"a studio product photo of {label}" for label in labels.values()]
        with self.torch.no_grad():
            inputs = self.processor(text=prompts, images=photo, return_tensors="pt", padding=True).to(self.device)
            probs = self.model(**inputs).logits_per_image.softmax(-1)[0].cpu().numpy()
        best = int(probs.argmax())
        return list(labels)[best], float(probs[best])
