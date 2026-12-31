import pytest
import torch
from torch.nn import functional as F
from indra_bit_engine import TieredLinear, pack_int4, unpack_int4, row_scores, pack_calibrated_feedback


def test_nibbles_and_metadata():
    w = torch.arange(16, dtype=torch.float32).repeat(2, 1)
    packed, scale, offset = pack_int4(w, 16)
    assert packed.shape == (2, 2)
    assert packed[0, 1].item() < 0
    torch.testing.assert_close(unpack_int4(packed, scale, offset, 16), w)
    assert packed.element_size() * packed.numel() == 16


@pytest.mark.parametrize("fraction", [0, .25, 1])
def test_forward_matches_reconstructed_weights(fraction):
    torch.manual_seed(4)
    w, x, bias = torch.randn(8, 256), torch.randn(2, 3, 256), torch.randn(8)
    layer = TieredLinear(w, fraction, 128, bias)
    dense = torch.empty_like(w)
    if layer.packed.shape[0]:
        low = unpack_int4(layer.packed, layer.scales, layer.offsets)
        if not layer.fp16_idx.numel():
            dense.copy_(low)
        else:
            dense[layer.int4_idx] = low
    if layer.fp16_idx.numel():
        dense[layer.fp16_idx] = layer.weight_fp16.float()
    torch.testing.assert_close(layer(x), F.linear(x, dense, bias))
    assert layer.storage_bytes() == sum(t.numel()*t.element_size() for t in layer.buffers())


def test_tier_ranks_actual_reconstruction_error():
    torch.manual_seed(6)
    w = torch.randn(12, 128)
    p, s, o = pack_int4(w)
    error = (w - unpack_int4(p, s, o)).abs().mean(1)
    layer = TieredLinear(w, .25)
    assert torch.equal(layer.fp16_idx, error.argsort(descending=True, stable=True)[:3])


def test_constant_groups_and_invalid_input():
    w = torch.full((2, 128), 2.0)
    p, s, o = pack_int4(w)
    torch.testing.assert_close(unpack_int4(p, s, o), w)
    with pytest.raises(ValueError):
        pack_int4(torch.zeros(2, 127))
    with pytest.raises(ValueError):
        pack_int4(torch.full((1, 128), float("nan")))


def test_activation_scores_match_output_error():
    torch.manual_seed(12)
    w, x = torch.randn(9, 128), torch.randn(7, 128)
    p, s, z = pack_int4(w)
    reconstructed = unpack_int4(p, s, z)
    expected = (F.linear(x, w) - F.linear(x, reconstructed)).square().mean(0)
    torch.testing.assert_close(row_scores(w, reconstructed, x, chunk_rows=3), expected)
    layer = TieredLinear(w, 1/3, calibration=x)
    assert torch.equal(layer.fp16_idx, expected.argsort(descending=True, stable=True)[:3])
    with pytest.raises(ValueError):
        row_scores(w, reconstructed, torch.zeros(2, 127))


@pytest.mark.parametrize("cols", [128, 256, 384])
def test_calibrated_feedback_preserves_format_and_calibration_error(cols):
    torch.manual_seed(81)
    w = torch.randn(19, cols)
    x = torch.randn(12, cols)
    x[:, 128:] += x[:, :1] * 3
    old = pack_int4(w)
    new = pack_calibrated_feedback(w, x)
    assert all(a.shape == b.shape and a.dtype == b.dtype for a, b in zip(old, new))
    old_error = row_scores(w, unpack_int4(*old), x)
    new_error = row_scores(w, unpack_int4(*new), x)
    assert torch.all(new_error <= old_error + 1e-5)
    layer = TieredLinear(w, 0, calibration=x, quantizer="calibrated-feedback")
    torch.testing.assert_close(layer(x), F.linear(x, unpack_int4(*new)))


def test_calibrated_feedback_requires_valid_inputs():
    w = torch.ones(2, 256)
    for x in (None, torch.zeros(0, 256), torch.zeros(3, 128), torch.full((3, 256), float('nan'))):
        with pytest.raises(ValueError):
            pack_calibrated_feedback(w, x)
    p, s, z = pack_calibrated_feedback(w, torch.zeros(3, 256))
    torch.testing.assert_close(unpack_int4(p, s, z), w)


def test_scale_search_includes_identity():
    from indra_scale import fake_symmetric, search_scale
    torch.manual_seed(34)
    w, x = torch.randn(24, 64), torch.randn(16, 64)
    scale, _ = search_scale([w], x, 16)
    old_error = ((w - fake_symmetric(w, 16)) @ x.T).square().sum()
    new_error = ((w - fake_symmetric(w * scale, 16) / scale) @ x.T).square().sum()
    assert new_error <= old_error + 1e-4


def test_refit_scales_reduces_stored_calibration_error():
    from indra_bit_engine import pack_symmetric_int4, refit_symmetric_scales
    torch.manual_seed(31)
    w, x = torch.randn(23, 512), torch.randn(64, 512)
    x[:, 256:] += .5 * x[:, :256]
    p, s, z = pack_symmetric_int4(w, 128)
    fitted = refit_symmetric_scales(w, p, s, x, 128, chunk_rows=7)
    before = row_scores(w, unpack_int4(p, s, z), x)
    after = row_scores(w, unpack_int4(p, fitted, z), x)
    assert torch.all(after <= before + 1e-5)
    assert torch.any(after < before - 1e-5)
    assert torch.isfinite(refit_symmetric_scales(w, p, s, torch.zeros_like(x), 128)).all()


def test_llama_scale_folding_preserves_outputs_and_calibration():
    from types import SimpleNamespace
    from evaluate_lm import collect_calibration
    from indra_scale import fold_llama_scales

    class Attention(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = torch.nn.Linear(32, 32)
            self.k_proj = torch.nn.Linear(32, 16)
            self.v_proj = torch.nn.Linear(32, 16)
            self.o_proj = torch.nn.Linear(32, 32)

        def forward(self, x):
            b, t, _ = x.shape
            q = self.q_proj(x).reshape(b, t, 4, 8).transpose(1, 2)
            k = self.k_proj(x).reshape(b, t, 2, 8).repeat_interleave(2, 2).transpose(1, 2)
            v = self.v_proj(x).reshape(b, t, 2, 8).repeat_interleave(2, 2).transpose(1, 2)
            a = (q @ k.transpose(-1, -2)).softmax(-1) @ v
            return self.o_proj(a.transpose(1, 2).reshape(b, t, 32))

    class MLP(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_proj = torch.nn.Linear(32, 64)
            self.up_proj = torch.nn.Linear(32, 64)
            self.down_proj = torch.nn.Linear(64, 32)

        def forward(self, x):
            return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))

    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.input_layernorm = torch.nn.LayerNorm(32)
            self.post_attention_layernorm = torch.nn.LayerNorm(32)
            self.self_attn, self.mlp = Attention(), MLP()

        def forward(self, x):
            x = x + self.self_attn(self.input_layernorm(x))
            return x + self.mlp(self.post_attention_layernorm(x))

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(model_type='llama', num_attention_heads=4, num_key_value_heads=2)
            self.model = torch.nn.Module()
            self.model.layers = torch.nn.ModuleList([Block(), Block()])
            self.embed = torch.nn.Embedding(40, 32)

        def forward(self, input_ids, use_cache=False):
            x = self.embed(input_ids)
            for layer in self.model.layers:
                x = layer(x)
            return x

    torch.manual_seed(17)
    model = Model().eval()
    tokens = torch.arange(16)
    before = model(tokens[None]).detach()
    cal = collect_calibration(model, tokens, torch.device('cpu'), group_size=8,
                              context=8, windows=2, samples=4)
    records = fold_llama_scales(model, cal, group_size=8)
    assert len(records) == 8
    torch.testing.assert_close(model(tokens[None]), before, rtol=2e-5, atol=2e-6)
    actual = collect_calibration(model, tokens, torch.device('cpu'), group_size=8,
                                 context=8, windows=2, samples=4)
    for name in cal:
        torch.testing.assert_close(cal[name], actual[name], rtol=3e-5, atol=3e-6)


@pytest.mark.parametrize("fraction", [0, .25, 1])
def test_symmetric_format_and_forward(fraction):
    from indra_bit_engine import pack_symmetric_int4
    torch.manual_seed(45)
    w, x, cal = torch.randn(16, 256), torch.randn(3, 256), torch.randn(12, 256)
    old = pack_symmetric_int4(w)
    new = pack_calibrated_feedback(w, cal, symmetric=True)
    assert new[2].numel() == 0
    assert torch.all(row_scores(w, unpack_int4(*new), cal) <=
                     row_scores(w, unpack_int4(*old), cal) + 1e-5)
    layer = TieredLinear(w, fraction, calibration=cal, quantizer="calibrated-symmetric")
    dense = w.half().float().clone()
    low = unpack_int4(layer.packed, layer.scales, layer.offsets) if layer.packed.shape[0] else None
    if not layer.fp16_idx.numel():
        assert not layer.int4_idx.numel()
        dense.copy_(low)
    elif low is not None:
        dense[layer.int4_idx] = low
    torch.testing.assert_close(layer(x), F.linear(x, dense))


def test_calibration_hooks_are_removed():
    from evaluate_lm import collect_calibration
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(128, 128)
        def forward(self, input_ids, use_cache=False):
            return self.proj(input_ids.float().unsqueeze(-1).expand(-1, -1, 128))
    model = Model()
    result = collect_calibration(model, torch.arange(16), torch.device("cpu"),
                                 context=4, windows=4, samples=2)
    assert result["proj"].shape == (8, 128)
    assert not model.proj._forward_pre_hooks


def test_model_evaluation_pipeline():
    from types import SimpleNamespace
    from evaluate_lm import evaluate, quantize_model

    class TinyLM(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = torch.nn.Embedding(128, 128)
            self.proj = torch.nn.Linear(128, 128)
            self.lm_head = torch.nn.Linear(128, 128)

        def forward(self, input_ids, labels=None, **kwargs):
            logits = self.lm_head(self.proj(self.embed(input_ids)))
            loss = None if labels is None else F.cross_entropy(
                logits[:, :-1].reshape(-1, 128), labels[:, 1:].reshape(-1))
            return SimpleNamespace(loss=loss, past_key_values=())

    model = TinyLM().eval()
    args = SimpleNamespace(context=8, chunks=2, decode_steps=2, repeats=1)
    tokens = torch.arange(32) % 128
    baseline = evaluate(model, tokens, args, torch.device("cpu"))
    assert quantize_model(model, .25, 128, False) == 1
    result = evaluate(model, tokens, args, torch.device("cpu"))
    assert baseline["scored_tokens"] == result["scored_tokens"] == 14
    assert result["tensor_storage_bytes"] < baseline["tensor_storage_bytes"]
    assert isinstance(model.proj, TieredLinear)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
def test_cuda_fused_matches_reference():
    import os
    if os.environ.get("INDRA_TEST_FUSED") != "1":
        pytest.skip("Set INDRA_TEST_FUSED=1 to compile the CUDA extension")
    torch.manual_seed(7)
    w = torch.randn(19, 256, device="cuda", dtype=torch.float16)
    x = torch.randn(1, 256, device="cuda", dtype=torch.float16)
    layer = TieredLinear(w, .2, fused=True)
    actual = layer(x)
    layer.fused = False
    torch.testing.assert_close(actual, layer(x), rtol=.01, atol=.03)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
def test_cuda_mixed_and_legacy_match():
    import os
    if os.environ.get("INDRA_TEST_FUSED") != "1":
        pytest.skip("Set INDRA_TEST_FUSED=1 to compile CUDA extensions")
    torch.manual_seed(29)
    w = torch.randn(37, 512, device="cuda", dtype=torch.float16)
    x = torch.randn(1, 512, device="cuda", dtype=torch.float16)
    for fraction in (0, .05, .5):
        layer = TieredLinear(w, fraction, fused=True)
        mixed = layer(x)
        layer.mixed_fused = False
        legacy = layer(x)
        layer.fused = False
        reference = layer(x)
        torch.testing.assert_close(mixed, legacy, rtol=.01, atol=.03)
        torch.testing.assert_close(mixed, reference, rtol=.01, atol=.03)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
def test_cuda_symmetric_matches_reference():
    import os
    if os.environ.get("INDRA_TEST_FUSED") != "1":
        pytest.skip("Set INDRA_TEST_FUSED=1 to compile CUDA extensions")
    torch.manual_seed(67)
    w = torch.randn(32, 256, device="cuda", dtype=torch.float16)
    x = torch.randn(1, 256, device="cuda", dtype=torch.float16)
    cal = torch.randn(8, 256, device="cuda", dtype=torch.float16)
    for fraction in (0, .25):
        layer = TieredLinear(w, fraction, fused=True, calibration=cal,
                             quantizer="calibrated-symmetric")
        actual = layer(x)
        layer.fused = False
        torch.testing.assert_close(actual, layer(x), rtol=.01, atol=.03)
