"""Per-category edit regions and prompts for the supplied mannequin (1122x1402)."""
import re
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

BASE_SIZE = (1122, 1402)
MAX_PIXELS = 1024 * 1024  # FLUX.2 klein resizes anything larger


@dataclass(frozen=True)
class Category:
    label: str
    zones: tuple  # (x0, y0, x1, y1) boxes limiting the body outline
    grow: int     # room around the body for looser garments, px
    crop: tuple   # (x0, y0, x1, y1) region sent to the model
    fit: str      # how it should sit on the mannequin
    on: tuple     # points the garment always covers, for segmentation
    off: tuple    # points it never covers


_SHORT_TOP = ((330, 176, 790, 425), (425, 176, 697, 705))
_LONG_TOP = ((270, 160, 850, 662), (425, 160, 697, 735))
LOWER = ("pants", "jogger", "trousers", "shorts")
WAIST = 600  # where the waistband should start
SHIRT_END = WAIST + 14  # in the guide image the shirt goes on behind the band, so no gap can open above it
_TOP_CROP = (240, 110, 880, 830)
_LEG_CROP = (320, 540, 800, 1340)
_HANDS = ((318, 700), (800, 700))
_TORSO = ((490, 420), (630, 420), (560, 560), (560, 620))
_UPPER_ARMS = ((395, 320), (725, 320))
_ABOVE_BELOW = ((560, 100), (560, 190), (500, 790), (620, 790), *_HANDS)
_ON_TOP, _OFF_TOP = _TORSO + _UPPER_ARMS, _ABOVE_BELOW + ((345, 520), (775, 520))
_ON_LONG, _OFF_LONG = _ON_TOP + ((335, 560), (785, 560)), _ABOVE_BELOW
_ON_LEGS = ((500, 614), (620, 614), (490, 720), (630, 720), (475, 900), (640, 900), (470, 1080), (645, 1080))
_OFF_LEGS = ((560, 560), (460, 1300), (655, 1300), *_HANDS)
_LONG_LEGS = ((415, WAIST - 20, 700, 1262),)  # the model may redraw the shirt just above, to tuck it in

TOES = (((440, 1286), (429, 1300), (425, 1314), (432, 1326), (456, 1331), (481, 1331), (493, 1321), (494, 1304), (490, 1286)),
        ((622, 1286), (619, 1304), (621, 1321), (633, 1331), (656, 1331), (681, 1326), (689, 1314), (686, 1300), (674, 1286)))

CATEGORIES = {
    "polo": Category("polo shirt", _SHORT_TOP, 30, _TOP_CROP,
                     "short sleeves ending mid upper arm, straight hem below the waist",
                     _ON_TOP, _OFF_TOP),
    "half_zip": Category("half-zip pullover", _LONG_TOP, 34, _TOP_CROP,
                         "long sleeves following the arms down to the wrists, hem at the hips, bare hands",
                     _ON_LONG, _OFF_LONG),
    "hoodie": Category("hoodie", _LONG_TOP, 40, _TOP_CROP,
                       "long sleeves following the arms down to the wrists, hood resting behind the neck, bare hands",
                     _ON_LONG, _OFF_LONG),
    "pants": Category("pants", _LONG_LEGS, 56, _LEG_CROP,
                      "the complete waistband flat and level at the waist, fully visible on top of the grey shirt, the same leg width, straight cut and full length as in image 2, hems at the ankles, bare feet",
                      _ON_LEGS, _OFF_LEGS),
    "jogger": Category("jogger pants", _LONG_LEGS, 56, _LEG_CROP,
                       "the complete waistband flat and level at the waist, fully visible on top of the grey shirt, the same relaxed leg width as in image 2, cuffs at the ankles, bare feet",
                      _ON_LEGS, _OFF_LEGS),
    "trousers": Category("tailored trousers", _LONG_LEGS, 56, _LEG_CROP,
                         "the complete waistband flat and level at the waist, fully visible on top of the grey shirt, the same leg width, pressed creases and full length as in image 2, hems at the ankles, bare feet",
                      _ON_LEGS, _OFF_LEGS),
    "shorts": Category("shorts", ((415, WAIST - 20, 700, 885),), 36, (300, 520, 812, 968),
                       "the complete waistband flat and level at the waist, fully visible on top of the grey shirt, the same leg width and length as in image 2, hems just above the knees, bare knees",
                       ((500, 614), (620, 614), (490, 700), (630, 700), (490, 800), (630, 800), (560, 670)),
                       ((560, 560), (480, 930), (640, 930), *_HANDS)),
    "belt": Category("belt", ((425, 590, 697, 680),), 14, (380, 480, 740, 780),
                     "fastened around the waist, buckle centred at the front",
                     ((560, 635), (480, 635), (640, 635)), ((560, 540), (560, 740), (480, 540), (640, 740))),
    "socks": Category("pair of socks", ((415, 1060, 700, 1345),), 16, (370, 1010, 746, 1386),
                      "one ordinary sock on each foot, with one smooth rounded toe end that hides all the toes",
                     ((465, 1230), (645, 1230), (460, 1290), (655, 1290)), ((470, 1030), (645, 1030), (555, 1250))),
    "cap": Category("baseball cap", ((480, 10, 640, 152),), 34, (410, 0, 710, 300),
                    "worn straight on the head, crown sitting low on the forehead, the whole curved brim pointing forward at the viewer and clearly visible with its stitching",
                     ((560, 50), (530, 70), (590, 70)), ((560, 165), (560, 280), (440, 60), (680, 60))),
    "beanie": Category("knit beanie", ((480, 10, 640, 128),), 26, (410, 0, 710, 300),
                       "pulled snugly over the top of the head down to the forehead, with the same knit pattern and the same bottom edge as in image 2",
                     ((560, 50), (530, 80), (590, 80)), ((560, 165), (560, 280), (440, 60), (680, 60))),
}


def body_mask(base: np.ndarray) -> np.ndarray:
    """Outline of the mannequin against its plain background."""
    blur = cv2.GaussianBlur(base, (5, 5), 0).astype(np.float32)
    bg = np.median(np.concatenate([blur[:, :40], blur[:, -40:]], axis=1), axis=1)
    diff = np.linalg.norm(blur - bg[:, None], axis=2)
    m = cv2.morphologyEx((diff > 16).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = np.zeros_like(m)
    cv2.drawContours(out, [max(contours, key=cv2.contourArea)], -1, 1, cv2.FILLED)
    return out


def edit_mask(base: np.ndarray, key: str) -> np.ndarray:
    """255 where the model may draw, 0 where the mannequin must stay."""
    if (base.shape[1], base.shape[0]) != BASE_SIZE:
        raise ValueError(f"Edit regions are defined for {BASE_SIZE}, got {base.shape[1::-1]}")
    cat = CATEGORIES[key]
    zone = np.zeros(base.shape[:2], np.uint8)
    for x0, y0, x1, y1 in cat.zones:
        zone[y0:y1, x0:x1] = 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * cat.grow + 1,) * 2)
    grown = cv2.dilate(body_mask(base) & zone, kernel)
    limit = np.zeros_like(grown)  # grow sideways, but stay off hands, face and feet
    for x0, y0, x1, y1 in cat.zones:
        limit[max(0, y0 - 8):y1 + 8, max(0, x0 - cat.grow):x1 + cat.grow] = 1
    return (grown & limit) * 255


def model_size(crop) -> tuple:
    """Largest size divisible by 16, within the model's limit, keeping the crop's shape."""
    w, h = crop[2] - crop[0], crop[3] - crop[1]
    scale = (MAX_PIXELS / (w * h)) ** 0.5
    return int(w * scale) // 16 * 16, int(h * scale) // 16 * 16


def model_inputs(base: np.ndarray, key: str, guide=False, region=None):
    """Return the (mannequin crop, mask) images at the model's size.

    guide: True to clean the mannequin up for rendering, or a full-size image to show the model instead.
    region: full-size mask of where the model may draw (default: the category's region).
    """
    crop = CATEGORIES[key].crop
    size = model_size(crop)
    shown = guide if isinstance(guide, np.ndarray) else guide_image(base, key) if guide else base
    image = Image.fromarray(shown).crop(crop).resize(size, Image.LANCZOS)
    region = edit_mask(base, key) if region is None else region
    mask = Image.fromarray(region).crop(crop).resize(size, Image.NEAREST)
    return image, mask


def _smooth_curve(points):
    """A closed rounded outline through a few points."""
    p = np.array(points, float)
    s = np.linspace(0, 1, 12, endpoint=False)[:, None]
    parts = []
    for i in range(len(p)):
        a, b, c, d = p[i - 1], p[i], p[(i + 1) % len(p)], p[(i + 2) % len(p)]
        parts.append(0.5 * (2 * b + (c - a) * s + (2 * a - 5 * b + 4 * c - d) * s**2 + (3 * b - a - 3 * c + d) * s**3))
    return np.round(np.concatenate(parts)).astype(np.int32)


def guide_image(base: np.ndarray, key: str) -> np.ndarray:
    """The mannequin as shown to the model, without details it would copy into the garment.

    Only a hint for the image model: the final images are always built on the untouched photo.
    """
    if key not in (*LOWER, "socks"):
        return base
    body = body_mask(base) > 0
    lab = cv2.cvtColor(base.astype(np.float32) / 255, cv2.COLOR_RGB2Lab)
    if key == "socks":  # replace the toes by one plain rounded shape per foot
        for points in TOES:
            shape = np.zeros(body.shape, np.uint8)
            cv2.fillPoly(shape, [_smooth_curve(points)], 1)
            weight = cv2.GaussianBlur(shape.astype(np.float32), (0, 0), 1.2)[..., None]
            y = np.arange(base.shape[0], dtype=np.float32)[:, None]
            tone = np.median(lab[1276:1286, points[0][0] + 12:points[-1][0] - 12].reshape(-1, 3), axis=0)
            light = np.broadcast_to(tone[0] + np.interp(y, [1290, 1312, 1331], [0, 2, -28]), body.shape)
            skin = np.dstack([light, np.full(body.shape, tone[1]), np.full(body.shape, tone[2])])
            lab = lab * (1 - weight) + skin * weight
    else:  # the shirt ends in a clean line just below the waist (behind the band), with bare mannequin below
        dark = (lab[..., 0] < 62) & body
        dark[:SHIRT_END], dark[842:], dark[:, :420], dark[:, 700:] = False, False, False, False
        _, labels, stats, _ = cv2.connectedComponentsWithStats(dark.astype(np.uint8))
        old = labels == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        lines = np.zeros_like(old)
        lines[620:655] = True  # shirt hem
        known = (old & ~lines).astype(np.float32)
        light = cv2.GaussianBlur(lab[..., 0] * known, (0, 0), 12) / np.maximum(cv2.GaussianBlur(known, (0, 0), 12), 1e-3)
        skin = np.median(lab[920:1000][body[920:1000]], axis=0)
        weight = cv2.dilate(old.astype(np.uint8), np.ones((5, 5), np.uint8)) * body
        weight[:SHIRT_END] = 0
        weight = cv2.GaussianBlur(weight.astype(np.float32), (0, 0), 0.8)[..., None]
        bare = np.dstack([np.clip(skin[0] + (light - 36) * 0.9, 45, 88), np.full_like(light, skin[1]),
                          np.full_like(light, skin[2])])
        lab = lab * (1 - weight) + bare * weight
    rgb = cv2.cvtColor(lab.astype(np.float32), cv2.COLOR_Lab2RGB)
    guide = np.clip(np.round(rgb * 255), 0, 255).astype(np.uint8)
    return np.where(edit_mask(base, key)[..., None] > 0, guide, base)


CLOSURE_SENTENCE = " Closures stay exactly as open or closed as in image 2."
# An instruction about a closure replaces the sentence above, so the two never disagree
CLOSURE_WORDS = re.compile(r"\b(un)?(zip\w*|button\w*|fasten\w*|snap\w*|clos\w*|open\w*|tied|untied)\b", re.I)


def build_prompt(key: str, instructions: str = "") -> str:
    """The prompt for one garment type. Typed instructions win over the photo where they differ."""
    cat = CATEGORIES[key]
    instructions = instructions.strip().rstrip(".")
    closures = "" if CLOSURE_WORDS.search(instructions) else CLOSURE_SENTENCE
    extra = f" Follow this instruction even where image 2 differs: {instructions}." if instructions else ""
    return (
        f"Dress the mannequin in image 1 in the exact {cat.label} from image 2, {cat.fit}. "
        f"Copy the {cat.label} from image 2 faithfully: same colour, fabric texture, seams, stitching, "
        f"collar, closures, pockets and hardware.{closures}"
        f"{extra} Natural fabric folds that follow the body. Keep the mannequin's pose, proportions, "
        "position, matte grey surface, lighting and plain cream background unchanged. "
        "Studio catalogue photo, sharp fabric detail."
    )
