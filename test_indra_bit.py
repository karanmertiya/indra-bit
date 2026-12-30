import pytest
import torch
from torch.nn import functional as F
from indra_bit_engine import TieredLinear, pack_int4, unpack_int4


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
    if layer.int4_idx.numel():
        dense[layer.int4_idx] = unpack_int4(layer.packed, layer.scales, layer.offsets)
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
