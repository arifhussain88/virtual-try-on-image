"""Input loading with clear, user-facing errors."""
from pathlib import Path

from PIL import Image, ImageOps, UnidentifiedImageError

MIN_SIDE = 400


class InputError(ValueError):
    """A problem with the user's file that the user can fix."""


def load_photo(path, min_side: int = MIN_SIDE) -> Image.Image:
    """Load a JPEG or PNG as RGB. The file's content decides, not its extension."""
    path = Path(path)
    if not path.is_file():
        raise InputError(f"File not found: {path}")
    try:
        with Image.open(path) as im:
            if im.format not in ("JPEG", "PNG"):
                raise InputError(f"Unsupported file type {im.format}: {path.name}. Use JPEG or PNG.")
            im.load()
            im = ImageOps.exif_transpose(im)
            if "A" in im.getbands() or "transparency" in im.info:
                rgba = im.convert("RGBA")
                im = Image.new("RGB", rgba.size, "white")
                im.paste(rgba, mask=rgba.getchannel("A"))
            else:
                im = im.convert("RGB")
    except InputError:
        raise
    except UnidentifiedImageError:
        raise InputError(f"{path.name} is not a readable image. Use JPEG or PNG.") from None
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError) as e:
        raise InputError(f"{path.name} is damaged or can't be read ({e}).") from None
    if min(im.size) < min_side:
        raise InputError(f"{path.name} is {im.width}x{im.height}px. The shortest side must be at least {min_side}px.")
    return im
