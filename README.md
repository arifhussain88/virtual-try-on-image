# Virtual try-on image automation

Turns a photo of one garment into two pixel-aligned PNGs on the supplied mannequin, at its native size (1122×1402):

- `product-color_mannequin.png`: the garment worn on the mannequin; pose, proportions and framing unchanged.
- `product-color_transparent.png`: the same garment on true transparency, same shape, scale and position.
  Every fully opaque pixel equals the mannequin image, pixel for pixel.

No manual retouching. Each run also writes a preview sheet and a `report.json` with the checks and a **pass** or
**needs review** status. Everything is free: open models on a free Kaggle T4 GPU.

How it works and why: [docs/EXPLANATION.md](docs/EXPLANATION.md).

## Quick start (Kaggle, free GPU)

The image model needs an NVIDIA GPU with 16 GB. A free Kaggle T4 is enough; all results here were made on one.

### Fastest: run the public notebook on your own Kaggle account

The [public upload-page notebook](https://www.kaggle.com/code/sayedarifhussain/notebook9180625559) has the
[image dataset](https://www.kaggle.com/datasets/sayedarifhussain/virtual-image-try-on) attached.

> Opening the notebook's link only shows a saved copy of an earlier run. Any `gradio.live` link in that saved
> output is dead: it stopped when that run ended. Make your own copy and run it, as below.

1. Sign in to [Kaggle](https://www.kaggle.com) (a free account). To turn on the GPU and the internet, Kaggle asks
   once for a verified phone number.
2. Open the [notebook](https://www.kaggle.com/code/sayedarifhussain/notebook9180625559) and click
   **Copy & Edit** (top right). This opens your own copy in the editor, and it runs on your account's free GPU
   quota.
3. In the editor's right-hand panel, under **Session options**, set:
   - **Accelerator:** GPU T4 x2
   - **Internet:** On

   Check that **Input** lists the "virtual Image try on" dataset. If it doesn't, choose **Add Input** and search
   for `virtual-image-try-on`.
4. Choose **Run all** (top menu). Don't use **Save Version**: a saved run stops as soon as the cells finish, and
   the page with it.
5. Wait for the last cell. Installing and loading the models takes about 5 to 10 minutes the first time. It then
   prints `Running on public URL: https://….gradio.live`. That link is yours: open it in any browser.
6. Keep the Kaggle tab open while you use the page. To finish, choose **Stop session** (power icon) so it stops
   using your GPU quota.

On the page, upload a product photo, check the mannequin and garment type, and press **Generate**. One product
takes about 3 minutes and gives `product-color_mannequin.png` and `product-color_transparent.png` at 1122×1402.

### Or build the notebooks yourself

1. On any PC, build the notebooks and the image bundle:
   ```
   python scripts/build_kaggle_bundle.py          # notebooks/kaggle_run_v7.ipynb + dist/vton_bundle.zip
   python scripts/build_kaggle_bundle.py --app    # notebooks/kaggle_app.ipynb (the upload page)
   ```
   The notebooks carry the project code; the zip holds the mannequin and product photos.
2. On Kaggle, upload `dist/vton_bundle.zip` as a dataset, import a notebook and add the dataset as input.
3. Settings: **Accelerator = GPU T4 x2**, **Internet = On**.
4. Run it:
   - **Batch** (`kaggle_run_v7`): **Save Version → Save & Run All**, then download `vton_final_v7.zip` (chosen PNGs,
     previews, reports) from the version's **Output** tab. It runs the 8 legwear products by default; set
     `ONLY = None` in cell 4 for all 22.
   - **Upload page** (`kaggle_app`): **Run all** and keep the tab open. Open the `https://….gradio.live` link it
     prints. Anyone with the link can use the page until the session stops.

## Setup on your own machine

Python 3.11. Any PC or Mac can run the tests, the upload page and the CLI in demo mode, and build the Kaggle
notebooks. Real results need an NVIDIA GPU with 16 GB (on the CPU the image model is far too slow), so without
one, generate on Kaggle.

### Windows (PowerShell)

```
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install torch
pip install -r requirements-gpu.txt
```

If PowerShell blocks the activate script, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.

### macOS (Terminal)

Install Python 3.11 first, e.g. with [Homebrew](https://brew.sh): `brew install python@3.11`. Apple silicon and
Intel both work.

```
cd path/to/virtual-try-on-image
python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
pip install torch
pip install -r requirements-gpu.txt
```

### Linux

As macOS, with your distribution's Python 3.11 (`python3.11 -m venv .venv`).

### With an NVIDIA GPU (Windows or Linux, 16 GB or more)

Instead of the plain `pip install torch`, install PyTorch with CUDA (pick the command for your CUDA version at
https://pytorch.org/get-started/locally/), then `pip install -r requirements-gpu.txt`. Run the page and the CLI
without `--demo`. Without a GPU they stop at once with a message, before downloading anything.

| File | Packages |
|---|---|
| `requirements.txt` | numpy, pillow, opencv-python-headless, pymatting, scipy, gradio, pytest |
| `requirements-gpu.txt` | diffusers 0.43.0, transformers, accelerate, safetensors (plus PyTorch: plain for tests, CUDA build for real results) |

The models download from Hugging Face on first use (about 17 GB in all):

| Model | Used for | Licence |
|---|---|---|
| `black-forest-labs/FLUX.2-klein-4B` | drawing the garment on the mannequin | Apache 2.0 |
| `facebook/sam2.1-hiera-large` | cutting the garment out of the render | Apache 2.0 |
| `laion/CLIP-ViT-B-32-laion2B-s34B-b79K` | detecting the garment type, ranking attempts | MIT |

### Environment variables

None required. Optional:

| Variable | Effect |
|---|---|
| `HF_HOME` | where the models are cached (default `~/.cache/huggingface`) |
| `HF_TOKEN` | Hugging Face token, only if downloads are rate-limited (no model here is gated) |

## Running

`--demo` (page and CLI) uses a stand-in that only pastes the photo: it tests the page and the file handling, not
the quality.

### Upload page

```
python -m vton.app            # GPU machine: loads the models
python -m vton.app --share    # the same, with a public link
python -m vton.app --demo     # any PC, no GPU
```

Open http://localhost:7860, then:
1. Upload the product photo (JPEG or PNG), or click one of the three examples.
2. Check the mannequin and the garment type (detected automatically, can be changed).
3. Press **Generate**. The page shows both PNGs, the overlay check, the status with its reasons and all three
   attempts, with download buttons for both PNGs. **Zoom**, in the corner of each image, shows it at 100% and
   200%; drag to move around.

### Command line

```
python -m vton.cli assets/Mens_Virtual_Try_On_Assets/products/07_men_shorts/stone_chino.png --category shorts
```

| Option | Default |
|---|---|
| `--category KEY` | detected from the photo. Keys: `polo`, `half_zip`, `hoodie`, `pants`, `jogger`, `trousers`, `shorts`, `belt`, `socks`, `cap`, `beanie` |
| `--instructions TEXT` | none. Added to the prompt; closures (zips, buttons) always stay as in the photo |
| `--mannequin FILE` | `men_mannequin.png` |
| `--out DIR` | `outputs/cli` (files go in `DIR/<name>/`) |
| `--name NAME` | product-color from the photo's name and type |
| `--assets DIR` | `assets/Mens_Virtual_Try_On_Assets` |
| `--demo` | off (needs `--category`, as detection needs the models) |

Progress goes to stderr; the status, notes and file paths to stdout. Exit codes: **0** passed, **1** needs review,
**2** input problem (message on stderr, nothing written), **3** generation failed, or no NVIDIA GPU.

### Tests

```
python -m pytest -q
```

They run on a CPU with stand-in models, plus a tiny random image model for the renderer.

## Inputs

- **Photo:** one garment, JPEG or PNG, plain front-on studio shot, shortest side at least 400 px (600 px or more
  for reliable fine detail).
- **Mannequin:** `assets/Mens_Virtual_Try_On_Assets/00_mannequin/men_mannequin.png`. The garment regions are
  measured on it; any other gives a clear error.
- **Garment types:** polo, half-zip, hoodie, pants, joggers, trousers, shorts, belt, socks, cap, beanie.

Input problems stop the run with a clear message:

| Problem | Message |
|---|---|
| Not JPEG or PNG (by content, not extension) | `Unsupported file type GIF: x.gif. Use JPEG or PNG.` |
| Not an image, or damaged | `x.jpg is not a readable image. Use JPEG or PNG.` / `x.png is damaged or can't be read (...)` |
| Too small | `x.jpg is 300x280px. The shortest side must be at least 400px.` |
| No garment found | `No garment found in the photo. Use a plain studio photo of one garment.` |
| Type not detected | `Choose the garment type: it could not be detected.` |

## Outputs

Three finished examples (polo, half-zip, shorts) are in [examples/](examples/README.md).

For a photo `olive_cargo.png` detected as pants, the folder `cargo-pants-olive/` holds:

| File | Contents |
|---|---|
| `cargo-pants-olive_mannequin.png` | garment on the mannequin, 1122×1402 RGB |
| `cargo-pants-olive_transparent.png` | the same garment, 1122×1402 RGBA |
| `cargo-pants-olive_preview.png` | product photo, then the transparent PNG unmoved on the original base, white and dark |
| `cargo-pants-olive_report.json` | status, notes, chosen attempt, time, and every attempt's checks |
| `cargo-pants-olive_attempt1_mannequin.png`, `_attempt1_render.png` … | each attempt and its raw render, for comparison |

The name comes from the file name, read as colour then style (the supplied photos' pattern). In code,
`output_name(stem, key, product=..., colour=...)` sets them explicitly.

### Flagged for review

The status is **needs review**, with the reasons in plain words in `notes`, when:

- **the photo can't be trusted for detail:** small, blurred or enlarged, garment close to the background colour,
  or an uncertain outline;
- **the best attempt fails a check:**
  - the mannequin's grey clothes show;
  - there are holes in the garment, gaps beside it, a rough waistband,
    or smudged fabric poking into a top's neck opening;
  - the mannequin moved;
  - the colour is far from the photo, or the result looks too unlike the product.

## Project layout

```
vton/
  pipeline.py    TryOn: plan attempts, render, finish, check, choose; preview and save
  generate.py    FLUX.2 klein renderer (fits a 16 GB T4)
  segment.py     SAM 2.1 garment mask from the render
  categories.py  per-type regions, prompts and the cleaned guide image
  place.py       hats placed from the photo; legwear guide fitted to the legs
  finish.py      drift fix, gap cover, soft edges, specks, colour, shirt tuck
  cutout.py      shape completion and alpha matting
  colour.py      product mask in the photo; colour matching in linear light
  compose.py     both outputs built from one layer; alignment checks
  quality.py     checks, review flags, penalty; CLIP similarity and detection
  io.py          photo loading and input errors
  app.py         upload page (Gradio)
  cli.py         command line
  demo.py        stand-in models for --demo
scripts/         Kaggle notebook builder
notebooks/       Kaggle notebooks (kaggle_run_v7: batch run; kaggle_app: upload page)
tests/           pytest suite
assets/          supplied mannequin and products
mockup/          early UI prototypes
```
