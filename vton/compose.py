"""Build both outputs from one garment layer, so they cannot drift apart."""
import numpy as np


def overlay(base: np.ndarray, layer: np.ndarray) -> np.ndarray:
    """Place an RGBA uint8 layer on an RGB uint8 base of the same size."""
    if base.shape[:2] != layer.shape[:2]:
        raise ValueError(f"Size mismatch: base {base.shape[:2]}, layer {layer.shape[:2]}")
    a = layer[..., 3:4].astype(np.uint32)
    mixed = layer[..., :3].astype(np.uint32) * a + base.astype(np.uint32) * (255 - a)
    return ((mixed + 127) // 255).astype(np.uint8)


def build_outputs(base: np.ndarray, colour: np.ndarray, alpha: np.ndarray):
    """Return (mannequin RGB, transparent RGBA) at the base's native size."""
    layer = np.dstack([colour, alpha]).astype(np.uint8)
    layer[alpha == 0] = 0
    return overlay(base, layer), layer


def alignment_report(base: np.ndarray, mannequin: np.ndarray, layer: np.ndarray) -> dict:
    """Measure the guarantees on finished images, e.g. PNGs read back from disk."""
    if not base.shape[:2] == mannequin.shape[:2] == layer.shape[:2]:
        return {"size_matches": False, "opaque_mismatch_px": None, "overlay_max_diff": None}
    opaque = layer[..., 3] == 255
    mismatch = (mannequin[opaque] != layer[..., :3][opaque]).any(axis=1).sum()
    diff = np.abs(overlay(base, layer).astype(int) - mannequin.astype(int)).max()
    return {"size_matches": True, "opaque_mismatch_px": int(mismatch), "overlay_max_diff": int(diff)}
