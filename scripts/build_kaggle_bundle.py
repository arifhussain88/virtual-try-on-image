"""Write the Kaggle pipeline notebook (carries its own code) and the image zip it needs as input.

    python scripts/build_kaggle_bundle.py         # notebooks/kaggle_run_v<VERSION>.ipynb + dist/vton_bundle.zip
    python scripts/build_kaggle_bundle.py --app   # notebooks/kaggle_app.ipynb: the upload page with a public link
"""
import argparse
import ast
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).parents[1]

VERSION = 7
APP_NEEDS = [r for r in (ROOT / "requirements.txt").read_text().split() if r.startswith("gradio")]

INTRO = """# Virtual try-on: legwear (version 7)
Before running: **Accelerator = GPU T4 x2**, **Internet = On**, and the image dataset added as input (same one as before).
Easiest: **Save Version -> Save & Run All (Commit)**. It runs in the background, the browser can be closed, and the
results stay in that version's **Output** tab. Or choose **Run all** and keep the tab open.

It runs the 8 legwear products (pants, joggers, trousers, shorts): 3 attempts each, checks them, keeps the best.
About 25 minutes plus model downloads. Set `ONLY = None` in cell 4 to run all 22 products.

Results, updated after every product so part of them can be downloaded at any time:
- `vton_final_v7.zip`: small, only the chosen PNGs, previews and reports
- `vton_results_v7.zip`: everything, including every attempt"""

GPU = """# 2. Check the GPU and find the images
import torch
from pathlib import Path
assert torch.cuda.is_available(), "No GPU. Set Accelerator to GPU T4 x2 in the notebook settings."
print(torch.cuda.get_device_name(0), round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1), "GB")
found = sorted(Path("/kaggle/input").rglob("00_mannequin/men_mannequin.png"))
assert found, "Images not found. Add the vton_bundle dataset as input."
ASSETS = found[0].parents[1]
print("Images:", ASSETS)"""

CODE = """# 3. Write the project code (no dataset update needed)
import sys
FILES = __FILES__
CODE_DIR = Path("/kaggle/working/code")
for name, text in FILES.items():
    (CODE_DIR / name).parent.mkdir(parents=True, exist_ok=True)
    (CODE_DIR / name).write_text(text, encoding="utf-8")
sys.path.insert(0, str(CODE_DIR))
print("Code ready:", list(FILES))"""

SETUP = """# 4. Encode the prompts, then load the models (long downloads on the first run)
import json, time, traceback
import numpy as np
from PIL import Image
from vton import generate
from vton.categories import CATEGORIES, build_prompt
from vton.io import load_photo
from vton.pipeline import GUIDED_PROMPT, TryOn, output_name, save
from vton.place import GUIDED, PLACED
from vton.quality import Similarity
from vton.segment import Segmenter

OUT = Path("/kaggle/working/results"); OUT.mkdir(exist_ok=True)
base = np.asarray(load_photo(ASSETS / "00_mannequin/men_mannequin.png"))
FOLDER_KEY = {"01_men_polo": "polo", "02_men_half_zip_midlayer": "half_zip", "03_men_hoodie": "hoodie",
              "04_men_pants": "pants", "05_men_jogger_pants": "jogger", "06_men_trousers": "trousers",
              "07_men_shorts": "shorts", "08_men_belts": "belt", "09_men_socks": "socks", "10_men_caps": "cap",
              "11_men_beanies": "beanie"}
ONLY = ["pants", "jogger", "trousers", "shorts"]  # None = all 22 products
PRODUCTS = [p for p in sorted((ASSETS / "products").glob("*/*.png")) if ONLY is None or FOLDER_KEY[p.parent.name] in ONLY]
prompts = []
for key in dict.fromkeys(FOLDER_KEY[p.parent.name] for p in PRODUCTS):
    if key not in PLACED:
        prompts.append(build_prompt(key))
    if key in GUIDED:
        prompts.append(build_prompt(key) + GUIDED_PROMPT.format(label=CATEGORIES[key].label))
embeds = generate.encode_prompts(prompts)
renderer = generate.Renderer()
renderer.set_precision(torch.float16)
tryon = TryOn(base, renderer, Segmenter(), embed=embeds.__getitem__, similarity=Similarity())
print(len(PRODUCTS), "products,", len(embeds), "prompts. Models loaded.")"""

RUN = """# 5. Run every product: attempts, checks, best choice, both PNGs, preview and report
import shutil, zipfile

def zip_results():
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    shutil.make_archive("/kaggle/working/vton_results_v7", "zip", OUT)
    with zipfile.ZipFile("/kaggle/working/vton_final_v7.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(OUT.rglob("*")):
            if f.is_file() and "_attempt" not in f.name:
                z.write(f, f.relative_to(OUT).as_posix())

summary = {}
for path in PRODUCTS:
    key = FOLDER_KEY[path.parent.name]
    name = output_name(path.stem, key)
    photo = load_photo(path)
    try:
        detected, chance = tryon.detect(photo)
        result = tryon.run(photo, key, progress=lambda message: None)
        report = save(result, base, photo, OUT / name, name)
        summary[name] = dict(status=report["status"], chosen=report["chosen_attempt"], seconds=report["seconds"],
                             detected=detected, detected_right=detected == key, notes=report["notes"],
                             penalties=[a["penalty"] for a in report["attempts"]])
    except Exception as e:
        summary[name] = dict(error=repr(e)[:400])
        traceback.print_exc()
    print(name, summary[name], f"GPU peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")
    zip_results()  # after every product, so a stopped run still leaves results
done = [r for r in summary.values() if "error" not in r]
print(len(done), "of", len(summary), "done,", sum(r["status"] == "pass" for r in done), "passed all checks,",
      sum(r["detected_right"] for r in done), "garment types detected correctly")"""

SHOW = """# 6. Show the previews and zip the results
import shutil
from IPython.display import display
for name, row in summary.items():
    if "error" not in row:
        print(name, row["status"], "attempt", row["chosen"], row["notes"])
        preview = Image.open(OUT / name / f"{name}_preview.png")
        display(preview.resize((preview.width // 2, preview.height // 2)))
zip_results()
print("Done. Download vton_final_v7.zip (small) or vton_results_v7.zip (everything) from the Output panel.")"""


APP_INTRO = """# Virtual try-on: upload page
Starts the Gradio page on Kaggle's GPU and prints a public **share link** (`https://....gradio.live`) to open in any browser.

**Viewing this on someone else's account?** What you see is a saved earlier run, and its link no longer works.
Click **Copy & Edit**, then follow the steps below in your own copy to get a link of your own.

Before running: **Accelerator = GPU T4 x2**, **Internet = On**, and the image dataset added as input (same one as before).
Then **Run all** and keep this tab open: the page works while the session runs (not with Save & Run All, which
stops when the cells finish). Loading the models takes a few minutes, plus downloads on the first run.

- Anyone with the link can use the page (and this GPU session) until the session stops; don't post it publicly.
- One product at a time: 3 attempts take about 3 minutes on a T4. Other visitors wait in line.
- Results are also saved under `/kaggle/working/code/outputs/app/`."""

APP_RUN = """# 4. Load the models and start the page
from vton import app
app.use_assets(ASSETS)
models = app.load_models()
app.launch(models, share=True)  # the share link is printed below; the page stops when this session ends"""


def build_notebook(app=False) -> dict:
    files = {f"vton/{f.name}": f.read_text(encoding="utf-8") for f in sorted((ROOT / "vton").glob("*.py"))}
    literal = "{\n" + "".join(f"    {k!r}: {v!r},\n" for k, v in files.items()) + "}"
    needs = (ROOT / "requirements-gpu.txt").read_text().split() + (APP_NEEDS if app else [])
    pip = "# 1. Install\n!pip install -q " + " ".join(f'"{r}"' for r in needs)
    code = CODE.replace("__FILES__", literal)
    sources = ([("markdown", APP_INTRO), ("code", pip), ("code", GPU), ("code", code), ("code", APP_RUN)] if app else
               [("markdown", INTRO), ("code", pip), ("code", GPU), ("code", code),
                ("code", SETUP), ("code", RUN), ("code", SHOW)])
    cells = []
    for i, (kind, text) in enumerate(sources):
        if kind == "code" and text is not pip:
            ast.parse(text)
        cell = {"cell_type": kind, "id": f"cell{i}", "metadata": {}, "source": text.splitlines(keepends=True)}
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)
    return {"cells": cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3",
            "language": "python"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--app", action="store_true", help="the upload page notebook instead of the batch run")
    args = parser.parse_args(argv)
    if args.app:
        nb = ROOT / "notebooks/kaggle_app.ipynb"
        nb.write_text(json.dumps(build_notebook(app=True), indent=1), encoding="utf-8")
        print(nb)
        return
    nb = ROOT / f"notebooks/kaggle_run_v{VERSION}.ipynb"
    nb.write_text(json.dumps(build_notebook(), indent=1), encoding="utf-8")
    bundle = ROOT / "dist/vton_bundle.zip"
    bundle.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(ROOT.glob("assets/**/*.png")):
            z.write(f, f.relative_to(ROOT).as_posix())
    print(nb, bundle, sep="\n")


if __name__ == "__main__":
    main()
