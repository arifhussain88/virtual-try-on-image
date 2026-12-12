"""Command line: one product photo in, the two aligned PNGs out.

    python -m vton.cli PHOTO [--category KEY] [--instructions TEXT] [--mannequin NAME] [--out DIR] [--name NAME]
    python -m vton.cli assets/.../07_men_shorts/stone_chino.png --category shorts --out results

Writes <name>_mannequin.png, <name>_transparent.png, <name>_preview.png and <name>_report.json, plus each attempt.
Exit code: 0 passed all checks, 1 needs review, 2 a problem with the input, 3 generation failed or no GPU.
"""
import argparse
import re
import sys
from pathlib import Path

from .categories import CATEGORIES
from .io import InputError, load_photo
from .pipeline import output_name, save
from . import app

PASSED, REVIEW, BAD_INPUT, FAILED = 0, 1, 2, 3


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m vton.cli", description=__doc__.splitlines()[0],
                                epilog="Garment types: " + ", ".join(f"{k} ({c.label})" for k, c in CATEGORIES.items()))
    p.add_argument("photo", help="front photo of one garment, JPEG or PNG")
    p.add_argument("--category", choices=list(CATEGORIES), metavar="KEY",
                   help="garment type (default: detected from the photo)")
    p.add_argument("--instructions", default="", metavar="TEXT", help='optional, e.g. "sleeves slightly longer"')
    p.add_argument("--mannequin", default="men_mannequin.png", metavar="FILE", help="file in the 00_mannequin folder")
    p.add_argument("--assets", metavar="DIR",
                   help="folder of the supplied images, if not ./assets/Mens_Virtual_Try_On_Assets")
    p.add_argument("--out", default=str(app.ROOT / "outputs" / "cli"), metavar="DIR",
                   help="output folder (default: outputs/cli)")
    p.add_argument("--name", metavar="NAME",
                   help="file name start, product-color (default: from the photo's name and type)")
    p.add_argument("--demo", action="store_true", help="stand-in renderer, no GPU models (checks the files only)")
    return p


def main(argv=None, models=None) -> int:
    args = parser().parse_args(argv)
    if args.assets:
        app.use_assets(args.assets)
    try:  # check the inputs before the slow model load
        photo = load_photo(args.photo)
        base = app.load_mannequin(args.mannequin)
        if args.name and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", args.name):
            raise InputError(f"--name {args.name!r}: use letters, digits, dots, dashes and underscores only.")
        if args.demo and not args.category:
            raise InputError("Give the garment type with --category: detection needs the GPU models.")
    except InputError as e:
        print(f"Error: {e}", file=sys.stderr)
        return BAD_INPUT

    try:
        models = models or (app.demo_models() if args.demo else app.load_models())
    except app.NoGPU as e:
        print(f"Error: {e}", file=sys.stderr)
        return FAILED
    try:
        result = models.tryon(base).run(photo, args.category, args.instructions, app.ATTEMPTS,
                                        progress=lambda message: print(message, file=sys.stderr))
    except InputError as e:  # e.g. no garment found in the photo
        print(f"Error: {e}", file=sys.stderr)
        return BAD_INPUT
    except RuntimeError as e:
        print(f"Generation failed: {e}", file=sys.stderr)
        return FAILED

    name = args.name or output_name(Path(args.photo).stem, result["key"])
    folder = Path(args.out) / name
    report = save(result, base, photo, folder, name)
    passed = report["status"] == "pass"
    print(f"{'Passed' if passed else 'Needs review'}: {result['label']}, attempt {report['chosen_attempt']} "
          f"of {len(result['candidates'])} chosen, {report['seconds']:.0f} s")
    for note in result["notes"]:
        print(f"  - {note}")
    for kind in ("mannequin", "transparent", "preview", "report"):
        print(folder / f"{name}_{kind}.{'json' if kind == 'report' else 'png'}")
    return PASSED if passed else REVIEW


if __name__ == "__main__":
    sys.exit(main())
