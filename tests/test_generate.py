"""Runs the real GPU code path on the CPU with a tiny random model."""
import numpy as np
import pytest
from PIL import Image

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")
from diffusers import (AutoencoderKLFlux2, FlowMatchEulerDiscreteScheduler, Flux2KleinPipeline,
                       Flux2Transformer2DModel)
from transformers import Qwen2TokenizerFast, Qwen3Config, Qwen3ForCausalLM

from vton import generate


@pytest.fixture(scope="module")
def tiny_model(tmp_path_factory):
    torch.manual_seed(0)
    pipe = Flux2KleinPipeline(
        scheduler=FlowMatchEulerDiscreteScheduler(),
        tokenizer=Qwen2TokenizerFast.from_pretrained("hf-internal-testing/tiny-random-Qwen2VLForConditionalGeneration"),
        text_encoder=Qwen3ForCausalLM(Qwen3Config(
            intermediate_size=16, hidden_size=16, num_hidden_layers=28, num_attention_heads=2,
            num_key_value_heads=2, vocab_size=151936, max_position_embeddings=512)),
        transformer=Flux2Transformer2DModel(
            patch_size=1, in_channels=4, num_layers=1, num_single_layers=1, attention_head_dim=16,
            num_attention_heads=2, joint_attention_dim=48, timestep_guidance_channels=256,
            axes_dims_rope=[4, 4, 4, 4], guidance_embeds=False),
        vae=AutoencoderKLFlux2(
            sample_size=32, in_channels=3, out_channels=3, down_block_types=("DownEncoderBlock2D",),
            up_block_types=("UpDecoderBlock2D",), block_out_channels=(4,), layers_per_block=1,
            latent_channels=1, norm_num_groups=1, use_quant_conv=False, use_post_quant_conv=False),
        is_distilled=True)
    path = tmp_path_factory.mktemp("tiny")
    pipe.save_pretrained(path)
    return str(path)


@pytest.fixture
def setup(tiny_model, monkeypatch):
    monkeypatch.setattr(generate, "MODEL_ID", tiny_model)
    monkeypatch.setattr(generate, "REFERENCE_SIZE", (64, 64))
    embeds = generate.encode_prompts(["a polo", "a polo"])
    assert list(embeds) == ["a polo"]
    rng = np.random.default_rng(0)
    image, product = (Image.fromarray(rng.integers(0, 256, (96, 64, 3), np.uint8)) for _ in range(2))
    return generate.Renderer(), (image, Image.new("L", image.size, 255), product, embeds["a polo"])


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_both_modes_and_precisions(setup, dtype):
    renderer, args = setup
    renderer.set_precision(dtype)
    for mode in ("inpaint", "edit", "inpaint"):
        a, b, c = (renderer.render(mode, *args, seed=s) for s in (0, 0, 1))
        assert a.size == (64, 96)
        assert np.array_equal(a, b), "same seed must repeat"
        assert not np.array_equal(a, c), "seeds must differ"


def test_detail_views_are_extra_references(setup, monkeypatch):
    renderer, (image, mask, product, embeds) = setup
    detail = Image.fromarray(np.random.default_rng(1).integers(0, 256, (40, 90, 3), np.uint8))
    plain = renderer.render("inpaint", image, mask, product, embeds, seed=0)
    seen = []
    encode = renderer.pipe._encode_vae_image
    monkeypatch.setattr(renderer.pipe, "_encode_vae_image", lambda image, **k: (seen.append(image.shape[0]), encode(image=image, **k))[1])
    both = renderer.render("inpaint", image, mask, product, embeds, seed=0, details=[detail])
    assert seen.count(1) >= 3 and max(seen) == 1  # mannequin, front view and detail view, each on its own
    assert both.size == plain.size and not np.array_equal(both, plain)
    assert renderer.render("edit", image, mask, product, embeds, seed=0, details=[detail]).size == (64, 96)


def test_works_again_after_a_failure(setup, monkeypatch):
    renderer, args = setup
    renderer.render("inpaint", *args, seed=0)
    real, freed = renderer.pipe.maybe_free_model_hooks, []
    monkeypatch.setattr(renderer.pipe, "maybe_free_model_hooks", lambda: (freed.append(1), real()))
    forward = renderer.parts["transformer"].forward
    def fail(*a, **k):
        raise torch.OutOfMemoryError("out of memory")
    renderer.parts["transformer"].forward = fail
    with pytest.raises(torch.OutOfMemoryError):
        renderer.render("inpaint", *args, seed=0)
    assert freed
    renderer.parts["transformer"].forward = forward
    renderer.render("inpaint", *args, seed=0)


def test_safe_attention_matches_and_avoids_bf16(monkeypatch):
    import torch.nn.functional as F
    q, k, v = (torch.randn(1, 2, 50, 16, dtype=torch.bfloat16) for _ in range(3))
    original, seen = F.scaled_dot_product_attention, []
    monkeypatch.setattr(F, "scaled_dot_product_attention",
                        lambda query, *a, **kw: (seen.append(query.dtype), original(query, *a, **kw))[1])
    plain = F.scaled_dot_product_attention(q, k, v)
    with generate.safe_attention(force=True):
        fixed = F.scaled_dot_product_attention(query=q, key=k, value=v, attn_mask=None, dropout_p=0.0)
    assert seen == [torch.bfloat16, torch.float32]
    assert fixed.dtype == torch.bfloat16 and torch.allclose(plain, fixed, atol=0.05)
