"""Upload page: one product photo in, the two aligned PNGs out.

    python -m vton.app            # GPU: loads FLUX.2 klein, SAM 2.1 and CLIP (Kaggle T4)
    python -m vton.app --share    # the same, with a public link (needed on Kaggle)
    python -m vton.app --demo     # any PC: stand-in renderer, to check the page itself (no AI model)
    --assets DIR                  # where the supplied images are, if not in ./assets (Kaggle: /kaggle/input/...)

The work is done by vton.pipeline.TryOn; this file only reads the inputs and lays out the results.
"""
import argparse
import html
import time
from pathlib import Path

import numpy as np
from PIL import Image

from .categories import BASE_SIZE, CATEGORIES, LOWER, build_prompt
from .quality import TOPS
from .io import InputError, load_photo
from .pipeline import GUIDED_PROMPT, TryOn, output_name, save
from .place import GUIDED, PLACED

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets" / "Mens_Virtual_Try_On_Assets"
MANNEQUINS = ASSETS / "00_mannequin"
# One-click examples: the three the brief asks for (a short-sleeved top, a zippered midlayer, shorts)
EXAMPLES = {"Polo shirt": "01_men_polo/midnight_pique.png", "Half-zip": "02_men_half_zip_midlayer/burgundy_fleece.png",
            "Shorts": "07_men_shorts/stone_chino.png"}
CALIBRATED = {"men_mannequin.png"}  # the garment regions in categories.py are measured on these
OUT = ROOT / "outputs" / "app"
ATTEMPTS = 3
TYPES = {c.label[0].upper() + c.label[1:]: k for k, c in CATEGORIES.items()}  # dropdown text -> category key

# What each check means to the person reading the page, in the order shown
CHECK_TEXT = {
    "segmentation_confidence": "Garment outline found cleanly",
    "uncovered_old_clothes_px": "Mannequin's grey clothes fully covered",
    "missing_garment_px": "No holes in the garment",
    "waist_roughness_px": "Waistband clean and level",
    "side_gap_px": "No gaps beside the garment",
    "neck_sliver_px": "Neck opening clean",
    "drift_px": "Mannequin left unchanged",
    "render_colour_error": "Colour close to the photo",
    "product_similarity": "Looks like the product photo",
}


class Models:
    """The parts TryOn needs, loaded once and shared by every run."""

    def __init__(self, renderer, segmenter, embed, similarity=None, demo=False):
        self.renderer, self.segmenter, self.embed, self.similarity, self.demo = (
            renderer, segmenter, embed, similarity, demo)

    def tryon(self, base):
        segmenter = self.segmenter(base) if callable(self.segmenter) else self.segmenter
        return TryOn(base, self.renderer, segmenter, self.embed, self.similarity)


NO_GPU = ("No NVIDIA GPU found: the image model needs one with 16 GB. Use --demo to try the page, "
          "or the Kaggle notebook (README, Quick start) for real results.")


class NoGPU(RuntimeError):
    """Real mode on a machine that can't run it. Raised before any model is downloaded."""


def require_gpu():
    try:
        import torch
    except ImportError:
        raise NoGPU("PyTorch is not installed (README, Setup). " + NO_GPU) from None
    if not torch.cuda.is_available():
        raise NoGPU(NO_GPU)


def load_models() -> Models:
    """The real models on the GPU. Prompts without typed instructions are encoded up front."""
    require_gpu()  # without it, 17 GB would download and then run for hours on the CPU
    import torch
    from . import generate
    from .quality import Similarity
    from .segment import Segmenter
    prompts = []
    for key, cat in CATEGORIES.items():
        if key not in PLACED:
            prompts.append(build_prompt(key))
        if key in GUIDED:
            prompts.append(build_prompt(key) + GUIDED_PROMPT.format(label=cat.label))
    cache = generate.encode_prompts(prompts)
    renderer = generate.Renderer()
    renderer.set_precision(torch.float16)

    def embed(prompt):
        if prompt not in cache:  # typed instructions: the text model is loaded again for this prompt
            cache.update(generate.encode_prompts([prompt]))
        return cache[prompt]

    return Models(renderer, Segmenter(), embed, Similarity())


def demo_models() -> Models:
    from .demo import DemoRenderer, DemoSegmenter
    return Models(DemoRenderer(), DemoSegmenter, embed=lambda prompt: prompt, demo=True)


def use_assets(folder):
    """Read the mannequins and examples from another copy of the supplied images."""
    global ASSETS, MANNEQUINS
    ASSETS = Path(folder)
    MANNEQUINS = ASSETS / "00_mannequin"


def example_photos() -> dict:
    """Label -> path, for the examples present in the image folder."""
    return {label: str(ASSETS / "products" / e) for label, e in EXAMPLES.items() if (ASSETS / "products" / e).is_file()}


def mannequin_choices() -> list:
    return sorted(p.name for p in MANNEQUINS.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg"))


def load_mannequin(name: str) -> np.ndarray:
    if not name:
        raise InputError("Choose a mannequin.")
    if name not in CALIBRATED:
        raise InputError(f"{name} can't be used yet: the garment areas are only measured for "
                         f"{', '.join(sorted(CALIBRATED))}.")
    base = load_photo(MANNEQUINS / name)
    if base.size != BASE_SIZE:
        raise InputError(f"{name} is {base.width} x {base.height}px; it was measured at {BASE_SIZE[0]} x {BASE_SIZE[1]}px.")
    return np.asarray(base)


def read_photo(path) -> Image.Image:
    if not path:
        raise InputError("Upload a product photo first.")
    return load_photo(path)


def detect(models: Models, path):
    """For the photo's upload event: (dropdown label or None, note under the dropdown)."""
    photo = read_photo(path)
    if models.similarity is None:
        return None, "Choose the garment type (auto-detection needs the GPU models)."
    key, chance = models.similarity.category(photo, {k: c.label for k, c in CATEGORIES.items()})
    label = next(t for t, k in TYPES.items() if k == key)
    return label, f"Auto-detected, {chance:.0%} sure. Change it if it's wrong."


def generate(models: Models, path, mannequin, type_label, instructions="", progress=None, out=None):
    """Run TryOn and save its files. Returns the result, the file paths and the output name."""
    photo = read_photo(path)
    base = load_mannequin(mannequin)
    if type_label not in TYPES:
        raise InputError("Choose the garment type.")
    key = TYPES[type_label]
    steps = 2 if key in PLACED else ATTEMPTS * 2 + 1
    done = [0]

    def step(message):
        done[0] += 1
        if progress is not None:  # not "if progress": gr.Progress has a length of 0, so it counts as false
            progress(min(done[0] / steps, 0.98), desc=message)

    result = models.tryon(base).run(photo, key, instructions or "", ATTEMPTS, progress=step)
    name = output_name(Path(path).stem, key)
    folder = Path(out or OUT) / f"{time.strftime('%Y%m%d-%H%M%S')}-{name}"
    save(result, base, photo, folder, name)
    files = {kind: folder / f"{name}_{kind}.png" for kind in ("mannequin", "transparent", "preview")}
    return result, files, name


def check_rows(result) -> list:
    """(passed, text) for each check on the chosen attempt, plus the two the brief asks for directly."""
    best = result["best"]
    report = best["report"]
    rows = [(report.get("opaque_mismatch_px", 0) == 0 and report.get("overlay_max_diff", 0) == 0,
             "Both PNGs line up pixel for pixel"),
            (tuple(best["layer"].shape[1::-1]) == BASE_SIZE, f"Native size, {BASE_SIZE[0]} x {BASE_SIZE[1]}px")]
    for name, text in CHECK_TEXT.items():
        if name not in best["checks"] or (name == "waist_roughness_px" and result["key"] not in LOWER) \
                or (name == "neck_sliver_px" and result["key"] not in TOPS):
            continue
        rows.append((name not in best["flags"], text))
    return rows


def status_html(result, name) -> str:
    ok = result["status"] == "pass"
    head = ("Passed" if ok else "Needs review")
    reasons = "".join(f"<li>{html.escape(n)}</li>" for n in result["notes"]
                      if not n.startswith("Check failed"))  # failed checks are marked in the list below
    rows = "".join(f'<li class="{"ok" if good else "bad"}">{"&#10003;" if good else "!"} {html.escape(t)}</li>'
                   for good, t in check_rows(result))
    return (f'<div class="status {"ok" if ok else "warn"}"><b>{head}</b>'
            f'<span>{html.escape(result["label"].capitalize())} · attempt {result["best"]["seed"] + 1} of '
            f'{len(result["candidates"])} chosen · {result["seconds"]:.0f} s</span></div>'
            + (f'<ul class="notes">{reasons}</ul>' if reasons else "")
            + f'<ul class="checks">{rows}</ul><p class="name">Files: <code>{html.escape(name)}_*.png</code></p>')


def attempt_gallery(result) -> list:
    best = result["best"]["seed"]
    return [(Image.fromarray(c["mannequin"]),
             f"{c['seed'] + 1} · " + ("chosen" if c["seed"] == best else "review" if c["flags"] else "pass"))
            for c in result["candidates"]]


CSS = """
.gradio-container{max-width:1320px!important}
#head h1{margin:0;font-size:24px} #head p{margin:2px 0 0;opacity:.75}
#transparent img{background:repeating-conic-gradient(#d6d6d6 0 25%,#fff 0 50%) 0 0/24px 24px}
.status{--ok:#0b7a42;--okbg:#e4f5ec;--warn:#9c5400;--warnbg:#fdf0de;--bad:#b42318;--badbg:#fdeceb}
.dark .status,.dark .checks,.dark .notes{--ok:#4fd08a;--okbg:#12301f;--warn:#f2a54a;--warnbg:#33240f;--bad:#ff7b6e;--badbg:#3a1613}
.checks,.notes{--ok:#0b7a42;--warn:#9c5400;--bad:#b42318}
.status{display:flex;flex-direction:column;gap:2px;padding:12px 14px;border-radius:10px}
.status *{color:inherit!important} .status b{font-size:18px} .status span{font-size:13px;opacity:.85}
.status.ok{background:var(--okbg);color:var(--ok)} .status.warn{background:var(--warnbg);color:var(--warn)}
.status.bad{background:var(--badbg);color:var(--bad)}
.notes{margin:10px 0 0 18px;padding:0} .notes li{color:var(--warn)!important}
.checks{list-style:none;margin:12px 0 0;padding:0} .checks li{padding:3px 0}
.checks li.ok{color:var(--ok)!important} .checks li.bad{color:var(--bad)!important;font-weight:600}
.name{margin-top:10px;font-size:13px;opacity:.8}
#status-panel{min-height:120px}  /* room for the progress bar, drawn over this panel */
"""


ZOOM_LEVELS = ["Fit", "100%", "200%"]  # the brief inspects at full size and at 200%
RESULT_IMAGES = ["result-mannequin", "transparent", "result-overlay"]
# Runs in the browser: steps one result image through ZOOM_LEVELS. Zoomed, the image keeps its pixels sharp,
# opens on the upper middle (a top's collar, legwear's waistband) and can be dragged or scrolled.
ZOOM_JS = """(id, reset) => {
  const levels = %s;
  const box = document.getElementById(id), img = box && box.querySelector('img');
  if (!img) return;
  const frame = img.parentElement;
  const button = [...box.querySelectorAll('button')].find(b => b.textContent.trim().startsWith('Zoom'));
  const next = reset ? 'Fit' : levels[(levels.indexOf(img.dataset.zoom || 'Fit') + 1) %% levels.length];
  img.dataset.zoom = next;
  if (button) button.textContent = 'Zoom: ' + next;
  if (next === 'Fit') { img.style.cssText = ''; frame.style.cssText = ''; return; }
  const s = parseInt(next) / 100, w = img.naturalWidth * s, h = img.naturalHeight * s;
  frame.style.cssText = 'display:block;overflow:auto;cursor:grab';
  img.style.cssText = `display:block;margin:0;max-width:none;max-height:none;width:${w}px;height:${h}px;` +
                      'object-fit:fill;image-rendering:pixelated';
  requestAnimationFrame(() => {
    frame.scrollLeft = w / 2 - frame.clientWidth / 2;
    frame.scrollTop = h * 0.22 - frame.clientHeight / 2;
  });
  if (frame.dataset.pan) return;
  frame.dataset.pan = '1';
  let drag = null;
  frame.addEventListener('pointerdown', e => {
    if ((img.dataset.zoom || 'Fit') === 'Fit') return;
    drag = {x: e.clientX, y: e.clientY, left: frame.scrollLeft, top: frame.scrollTop};
    frame.setPointerCapture(e.pointerId);
  });
  frame.addEventListener('pointermove', e => {
    if (drag) { frame.scrollLeft = drag.left - (e.clientX - drag.x); frame.scrollTop = drag.top - (e.clientY - drag.y); }
  });
  frame.addEventListener('pointerup', () => { drag = null; });
}""" % ZOOM_LEVELS


def build(models: Models):
    import gradio as gr

    def result_image(elem_id, **kwargs):
        """A result image with a Zoom button in its corner toolbar, beside fullscreen and download."""
        zoom = gr.Button(f"Zoom: {ZOOM_LEVELS[0]}", size="sm")
        image = gr.Image(type="filepath", format="png", show_label=False, interactive=False, elem_id=elem_id,
                         buttons=["download", "fullscreen", zoom], **kwargs)
        zoom.click(None, None, None, js=f"() => ({ZOOM_JS})('{elem_id}', false)")
        return image

    def on_photo(path):
        if not path:
            return gr.update(value=None, info="Upload a photo and the type is detected."), ""
        try:
            label, note = detect(models, path)
        except InputError as e:
            return gr.update(value=None, info="Upload a photo and the type is detected."), f"**{e}**"
        return gr.update(value=label, info=note), ""

    def on_generate(path, mannequin, type_label, progress=gr.Progress()):
        try:
            result, files, name = generate(models, path, mannequin, type_label, progress=progress)
        except (InputError, RuntimeError) as e:  # shown in the status panel, earlier results stay on screen
            message = str(e) if isinstance(e, InputError) else f"Generation failed: {e}"
            gr.Warning(message)
            return (gr.skip(),) * 3 + (f'<div class="status bad"><b>Can\'t generate</b>'
                                       f'<span>{html.escape(message)}</span></div>',) + (gr.skip(),) * 3
        return (str(files["mannequin"]), str(files["transparent"]), str(files["preview"]),
                status_html(result, name), attempt_gallery(result),
                gr.update(value=str(files["mannequin"]), interactive=True),
                gr.update(value=str(files["transparent"]), interactive=True))

    with gr.Blocks(title="Virtual try-on") as page:
        gr.HTML('<div id="head"><h1>Virtual try-on</h1><p>One product photo in: the garment on the mannequin, '
                'and the same garment as a transparent layer that lines up with it exactly.</p></div>'
                + ('<p><b>Demo mode:</b> a stand-in pastes the photo instead of the AI model, '
                   'to check the page only.</p>' if models.demo else ""))
        with gr.Row(equal_height=False):
            with gr.Column(scale=4, min_width=300):
                photo = gr.File(label="Product photo (JPEG or PNG, one garment)")  # any file: load_photo explains what is wrong
                photo_error = gr.Markdown()
                examples = example_photos()
                if examples:
                    gr.Examples([[p] for p in examples.values()], inputs=[photo], label="Or try an example",
                                example_labels=list(examples))
                choices = mannequin_choices()
                mannequin = gr.Dropdown(choices, value=next(iter(CALIBRATED & set(choices)), None), label="Mannequin")
                garment = gr.Dropdown(list(TYPES), value=None, label="Garment type", info="Upload a photo and the type is detected.")
                run = gr.Button("Generate", variant="primary")
                gr.Markdown(f"{ATTEMPTS} attempts are made and the best one is kept.")
            with gr.Column(scale=7, min_width=360):
                with gr.Tabs():
                    with gr.Tab("Mannequin PNG"):
                        out_mannequin = result_image("result-mannequin", height=640)
                    with gr.Tab("Transparent PNG"):
                        out_layer = result_image("transparent", height=640)
                    with gr.Tab("Overlay check"):
                        out_preview = result_image("result-overlay")
                        gr.Markdown("The transparent PNG, unmoved, on the original mannequin, on white and "
                                    "on dark. **Zoom** (corner of each image) shows 100% "
                                    "and 200%; drag to move.")
                with gr.Accordion(f"All {ATTEMPTS} attempts", open=False):
                    attempts = gr.Gallery(columns=ATTEMPTS, height=360, show_label=False, object_fit="contain")
            with gr.Column(scale=3, min_width=260):
                status = gr.HTML("<p>Results and checks appear here.</p>", elem_id="status-panel")
                save_mannequin = gr.DownloadButton("Download mannequin PNG", variant="primary", interactive=False)
                save_layer = gr.DownloadButton("Download transparent PNG", interactive=False)
        photo.change(on_photo, photo, [garment, photo_error])
        inputs = [photo, mannequin, garment]
        # Empty the status panel first: the progress bar is drawn over it, and old text would show through
        run.click(None, None, None, js="() => {" + "".join(  # a new result opens at Fit
            f"({ZOOM_JS})('{i}', true);" for i in RESULT_IMAGES) + "}")
        run.click(lambda: "", None, status, queue=False, show_progress="hidden").then(
            on_generate, inputs, [out_mannequin, out_layer, out_preview, status, attempts, save_mannequin, save_layer],
            concurrency_limit=1)  # one GPU: runs wait in line
    return page


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--demo", action="store_true", help="stand-in renderer, no GPU models")
    parser.add_argument("--share", action="store_true", help="public link (Kaggle)")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--assets", help="folder of the supplied images (holds 00_mannequin and products)")
    args = parser.parse_args(argv)
    if args.assets:
        use_assets(args.assets)
    try:
        models = demo_models() if args.demo else load_models()
    except NoGPU as e:
        parser.exit(2, f"Error: {e}\n")
    launch(models, share=args.share, port=args.port)


def launch(models: Models, share=False, port=None):
    """Start the page. In a notebook (Kaggle) it returns at once and the page runs while the session lasts."""
    import gradio as gr
    OUT.mkdir(parents=True, exist_ok=True)
    return build(models).queue().launch(share=share, server_port=port, inline=False,  # no inline frame in a notebook
                                        css=CSS, allowed_paths=[str(OUT), str(ASSETS)],
                                        theme=gr.themes.Soft(primary_hue="indigo"))


if __name__ == "__main__":
    main()
