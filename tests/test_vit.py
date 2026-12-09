"""Correctness tests for the from-scratch components.

Run with:  pytest -q
"""

import pytest
import torch
import torch.nn as nn

from vit import (
    DropPath,
    LayerNorm,
    MultiHeadSelfAttention,
    PatchEmbedding,
    VisionTransformer,
    count_parameters,
    patchify,
    unpatchify,
)
from vit.visualization import attention_rollout, mean_attention_distance

torch.manual_seed(0)


# ----------------------------------------------------------------- patches --
def test_patchify_shape_and_order():
    img = torch.arange(1 * 1 * 4 * 4, dtype=torch.float32).reshape(1, 1, 4, 4)
    patches = patchify(img, patch_size=2)
    assert patches.shape == (1, 4, 4)
    # First patch is the top-left 2x2 block, second is the top-right block (row-major order).
    assert patches[0, 0].tolist() == [0, 1, 4, 5]
    assert patches[0, 1].tolist() == [2, 3, 6, 7]
    assert patches[0, 2].tolist() == [8, 9, 12, 13]


def test_unpatchify_inverts_patchify():
    img = torch.randn(2, 3, 32, 32)
    assert torch.equal(unpatchify(patchify(img, 4), 4, 3, 32, 32), img)


def test_patchify_rejects_indivisible_size():
    with pytest.raises(ValueError):
        patchify(torch.randn(1, 1, 30, 30), 4)


def test_patch_embedding_conv_equals_linear_projection():
    """Conv2d(kernel=stride=P) == Linear on flattened patches (Eq. 1 of the paper)."""
    b, c, size, p, d = 2, 3, 32, 4, 48
    embed = PatchEmbedding(size, p, c, d)
    x = torch.randn(b, c, size, size)

    linear = nn.Linear(p * p * c, d)
    with torch.no_grad():
        # conv weight (D, C, P, P) -> linear weight over (P, P, C)-flattened patches
        linear.weight.copy_(embed.proj.weight.permute(0, 2, 3, 1).reshape(d, -1))
        linear.bias.copy_(embed.proj.bias)

    assert embed(x).shape == (b, (size // p) ** 2, d)
    torch.testing.assert_close(embed(x), linear(patchify(x, p)), rtol=1e-4, atol=1e-5)


# --------------------------------------------------------------- attention --
def test_attention_matches_pytorch_multihead_attention():
    d, heads = 64, 4
    ours = MultiHeadSelfAttention(d, heads).eval()
    ref = nn.MultiheadAttention(d, heads, batch_first=True).eval()
    with torch.no_grad():
        ref.in_proj_weight.copy_(ours.qkv.weight)
        ref.in_proj_bias.copy_(ours.qkv.bias)
        ref.out_proj.weight.copy_(ours.proj.weight)
        ref.out_proj.bias.copy_(ours.proj.bias)

    x = torch.randn(3, 17, d)
    out, attn = ours(x, return_attention=True)
    ref_out, ref_attn = ref(x, x, x, need_weights=True, average_attn_weights=False)
    torch.testing.assert_close(out, ref_out, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(attn, ref_attn, rtol=1e-4, atol=1e-5)


def test_attention_rows_are_probability_distributions():
    _, attn = MultiHeadSelfAttention(32, 4)(torch.randn(2, 10, 32), return_attention=True)
    assert attn.shape == (2, 4, 10, 10)
    assert (attn >= 0).all()
    torch.testing.assert_close(attn.sum(-1), torch.ones(2, 4, 10))


def test_attention_rejects_bad_head_count():
    with pytest.raises(ValueError):
        MultiHeadSelfAttention(30, 4)


# ------------------------------------------------------------------ layers --
def test_layernorm_matches_pytorch():
    ours, ref = LayerNorm(48), nn.LayerNorm(48, eps=1e-6)
    with torch.no_grad():
        ours.weight.normal_()
        ours.bias.normal_()
        ref.weight.copy_(ours.weight)
        ref.bias.copy_(ours.bias)
    x = torch.randn(4, 9, 48) * 3 + 1
    torch.testing.assert_close(ours(x), ref(x), rtol=1e-4, atol=1e-5)


def test_drop_path_is_identity_at_eval_and_unbiased_in_training():
    layer = DropPath(0.3)
    x = torch.ones(20000, 4)
    assert torch.equal(layer.eval()(x), x)
    y = layer.train()(x)
    kept = y[:, 0] != 0
    torch.testing.assert_close(y[kept], torch.full_like(y[kept], 1 / 0.7))  # survivors are rescaled
    assert torch.equal(y[~kept], torch.zeros_like(y[~kept]))  # whole sample dropped, not single values
    assert y.mean().item() == pytest.approx(1.0, abs=0.03)  # expectation unchanged


# ------------------------------------------------------------------- model --
@pytest.mark.parametrize(
    "img_size,patch,channels,classes",
    [(28, 4, 1, 10), (28, 7, 1, 10), (32, 4, 3, 10), (32, 8, 3, 100)],
)
def test_vit_output_and_attention_shapes(img_size, patch, channels, classes):
    depth, heads = 3, 4
    model = VisionTransformer(img_size, patch, channels, classes, embed_dim=32, depth=depth, num_heads=heads)
    x = torch.randn(2, channels, img_size, img_size)
    logits, attns = model(x, return_attention=True)
    tokens = (img_size // patch) ** 2 + 1
    assert logits.shape == (2, classes)
    assert len(attns) == depth
    assert all(a.shape == (2, heads, tokens, tokens) for a in attns)
    assert model(x).shape == (2, classes)


def test_gradients_reach_cls_token_and_positional_embedding():
    model = VisionTransformer(embed_dim=32, depth=2, num_heads=2)
    model(torch.randn(4, 1, 28, 28)).sum().backward()
    for name in ("cls_token", "pos_embed", "patch_embed.proj.weight", "head.weight"):
        grad = dict(model.named_parameters())[name].grad
        assert grad is not None and grad.abs().sum() > 0, name


def test_model_is_deterministic_in_eval_mode():
    model = VisionTransformer(embed_dim=32, depth=2, num_heads=2, dropout=0.5, drop_path_rate=0.5).eval()
    x = torch.randn(2, 1, 28, 28)
    torch.testing.assert_close(model(x), model(x))


def test_parameter_count_is_reasonable():
    model = VisionTransformer(28, 4, 1, 10, embed_dim=64, depth=6, num_heads=4, mlp_ratio=2.0)
    assert 150_000 < count_parameters(model) < 300_000


def test_can_overfit_a_tiny_batch():
    """Sanity check: the full model + optimizer can memorize 16 random images."""
    torch.manual_seed(0)
    model = VisionTransformer(28, 7, 1, 4, embed_dim=32, depth=2, num_heads=2, mlp_ratio=2.0)
    x, y = torch.randn(16, 1, 28, 28), torch.randint(0, 4, (16,))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for _ in range(150):
        opt.zero_grad()
        loss = nn.functional.cross_entropy(model(x), y)
        loss.backward()
        opt.step()
    assert (model(x).argmax(1) == y).float().mean().item() == 1.0


# ----------------------------------------------------------- visualization --
def test_attention_rollout_and_distance():
    model = VisionTransformer(32, 4, 3, 10, embed_dim=32, depth=3, num_heads=4).eval()
    _, attns = model(torch.randn(2, 3, 32, 32), return_attention=True)
    rollout = attention_rollout(attns)
    assert rollout.shape == (2, 64)
    assert (rollout >= 0).all()
    dist = mean_attention_distance(attns, grid_size=8, patch_size=4)
    assert dist.shape == (3, 4)
    assert (dist > 0).all()
