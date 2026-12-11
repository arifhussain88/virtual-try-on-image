"""Draw every category's edit area (red) and crop (blue) on the mannequin."""
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))
from vton.categories import CATEGORIES, edit_mask
from vton.io import load_photo

base = np.asarray(load_photo(ROOT / "assets/Mens_Virtual_Try_On_Assets/00_mannequin/men_mannequin.png"))
w, h = 374, 467
sheet = Image.new("RGB", (w * 6, (h + 20) * 2), "white")
for i, (key, cat) in enumerate(CATEGORIES.items()):
    m = edit_mask(base, key)[..., None] / 255 * 0.45
    im = Image.fromarray((base * (1 - m) + np.array([230, 30, 30]) * m).astype(np.uint8))
    ImageDraw.Draw(im).rectangle(cat.crop, outline="blue", width=4)
    pos = (i % 6 * w, i // 6 * (h + 20))
    sheet.paste(im.resize((w, h)), (pos[0], pos[1] + 20))
    ImageDraw.Draw(sheet).text((pos[0] + 8, pos[1] + 4), key, fill="black")
out = ROOT / "outputs/regions.png"
out.parent.mkdir(exist_ok=True)
sheet.save(out)
print(out)
