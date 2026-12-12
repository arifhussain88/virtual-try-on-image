"""GPU step: FLUX.2 klein 4B renders the garment on the mannequin crop.

Fits a free 16 GB T4: prompts are encoded first with only the text model loaded,
and attention runs in a precision the T4 has a memory-efficient kernel for.
"""
import gc
from contextlib import contextmanager

import numpy as np
import torch
import torch.nn.functional as F
from diffusers import Flux2KleinInpaintPipeline, Flux2KleinPipeline
from PIL import Image

MODEL_ID = "black-forest-labs/FLUX.2-klein-4B"
STEPS = 4  # the distilled model is made for 4 steps
REFERENCE_SIZE = (768, 768)
DTYPE = torch.bfloat16
PIPELINES = {"edit": Flux2KleinPipeline, "inpaint": Flux2KleinInpaintPipeline}
MAX_DETAILS = 2  # each detail view adds about a fifth to the render time


def free_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@contextmanager
def safe_attention(force: bool = False):
    """Run bfloat16 attention in float32 on GPUs older than Ampere, such as the T4.

    They have no memory-efficient bfloat16 kernel, so PyTorch would build the full
    attention matrix: 10.5 GB for one of our images.
    """
    old_gpu = torch.cuda.is_available() and torch.cuda.get_device_capability() < (8, 0)
    if not (force or old_gpu):
        yield
        return
    original = F.scaled_dot_product_attention

    def attention(query, key, value, attn_mask=None, **kwargs):
        if query.dtype != torch.bfloat16:
            return original(query, key, value, attn_mask=attn_mask, **kwargs)
        if attn_mask is not None and attn_mask.is_floating_point():
            attn_mask = attn_mask.float()
        out = original(query.float(), key.float(), value.float(), attn_mask=attn_mask, **kwargs)
        return out.to(query.dtype)

    F.scaled_dot_product_attention = attention
    try:
        yield
    finally:
        F.scaled_dot_product_attention = original


def encode_prompts(prompts) -> dict:
    """Turn prompts into embeddings (kept on the CPU), then unload the text model."""
    pipe = Flux2KleinPipeline.from_pretrained(MODEL_ID, transformer=None, vae=None, dtype=DTYPE)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pipe.text_encoder.to(device)
    with torch.no_grad(), safe_attention():
        out = {p: pipe.encode_prompt(prompt=p, device=device)[0].cpu() for p in dict.fromkeys(prompts)}
    del pipe
    free_memory()
    return out


def _cast_inputs(module, args, kwargs):
    for k in ("hidden_states", "encoder_hidden_states", "timestep"):
        if kwargs.get(k) is not None:
            kwargs[k] = kwargs[k].to(module.dtype)
    return args, kwargs


def _cast_output(module, args, output):
    return tuple(o.to(DTYPE) if torch.is_tensor(o) else o for o in output)


class Renderer:
    """Holds the image model. Give it embeddings from encode_prompts."""

    def __init__(self, pipe=None):
        pipe = pipe or Flux2KleinPipeline.from_pretrained(
            MODEL_ID, text_encoder=None, tokenizer=None, dtype=DTYPE)
        self.parts = pipe.components
        self.parts["transformer"].register_forward_pre_hook(_cast_inputs, with_kwargs=True)
        self.parts["transformer"].register_forward_hook(_cast_output)
        self.pipe = self.mode = None

    def set_precision(self, dtype):
        """float16 is much faster on a T4, bfloat16 is the model's native format."""
        self.parts["transformer"].to(dtype)

    def _use(self, mode: str):
        if mode != self.mode:
            self.pipe = PIPELINES[mode](**self.parts, is_distilled=True)
            if torch.cuda.is_available():
                self.pipe.enable_model_cpu_offload()
            if mode == "inpaint":  # this pipeline reads a list of references as one batch: give each its own place
                prepare = self.pipe.prepare_image_latents
                def separate(images, *args, **kwargs):
                    return prepare([t[i:i + 1] for t in images for i in range(t.shape[0])], *args, **kwargs)
                self.pipe.prepare_image_latents = separate
            self.mode = mode

    def render(self, mode: str, image: Image.Image, mask: Image.Image, product: Image.Image,
               prompt_embeds: torch.Tensor, seed: int, details=()) -> Image.Image:
        """details: optional close-up photos of the same product, shown to the model after the front view."""
        self._use(mode)
        product = product.resize(REFERENCE_SIZE, Image.LANCZOS)
        references = [product] + [_fit(d.convert("RGB"), REFERENCE_SIZE) for d in list(details)[:MAX_DETAILS]]
        device = "cuda" if torch.cuda.is_available() else "cpu"
        args = dict(prompt_embeds=prompt_embeds.to(device, DTYPE), num_inference_steps=STEPS,
                    guidance_scale=1.0, generator=torch.Generator("cpu").manual_seed(seed))
        if mode == "edit":
            args.update(image=[image, *references], width=image.width, height=image.height)
        else:
            args.update(image=image, image_reference=references if details else product, mask_image=mask, strength=1.0)
        done = False
        try:
            with safe_attention():
                out = self.pipe(**args).images[0]
            done = True
        finally:
            if not done:  # a failed run must not leave the model on the GPU
                self.pipe.maybe_free_model_hooks()
                free_memory()
        if np.asarray(out).std() < 3:
            raise RuntimeError("The model returned a blank image (numeric precision problem).")
        return out


def _fit(photo: Image.Image, size) -> Image.Image:
    """Scale a detail view to fit the reference size without distortion, on its own edge colour."""
    edge = np.concatenate([np.asarray(photo)[[0, -1]].reshape(-1, 3), np.asarray(photo)[:, [0, -1]].reshape(-1, 3)])
    canvas = Image.new("RGB", size, tuple(int(v) for v in np.median(edge, axis=0)))
    photo = photo.copy()
    photo.thumbnail(size, Image.LANCZOS)
    canvas.paste(photo, ((size[0] - photo.width) // 2, (size[1] - photo.height) // 2))
    return canvas
