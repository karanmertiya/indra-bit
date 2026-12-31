"""Fold calibration-selected channel scales into Llama projection weights."""
import torch
from torch import nn


def fake_symmetric(weight, group_size):
    """Simulate the stored symmetric INT4 scale without packing the nibbles."""
    groups = weight.float().reshape(weight.shape[0], -1, group_size)
    scales = (groups.abs().amax(-1, keepdim=True) / 7).clamp_min(1e-5).half().float()
    return ((groups / scales).round().clamp(-8, 7) * scales).reshape_as(weight)


@torch.no_grad()
def search_scale(weights, inputs, group_size, strength=1.0, statistic=None, expand=None):
    """Choose a scale using calibration output MSE, including the identity scale."""
    if not 0 <= strength <= 1 or inputs.ndim != 2 or not inputs.shape[0]:
        raise ValueError("Expected nonempty calibration inputs and strength in [0, 1]")
    device = weights[0].device
    x = inputs.to(device=device, dtype=torch.float32)
    if not torch.isfinite(x).all() or any(w.shape[1] != x.shape[1] or
            w.shape[1] % group_size for w in weights):
        raise ValueError("Invalid calibration inputs or group size")
    stat = x.abs().mean(0) if statistic is None else statistic.to(device=device, dtype=torch.float32)
    stat = stat.clamp_min(1e-6)
    expand = (lambda s: s) if expand is None else expand
    ws = [w.detach().float() for w in weights]
    best_error, best_scale, best_alpha = float('inf'), None, 0.0
    for alpha in (0.0, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1.0):
        compact = stat.pow(alpha)
        compact = (compact / (compact.max() * compact.min()).sqrt()).clamp(.25, 4)
        scale = expand(compact)
        error = torch.zeros((), device=device)
        for w in ws:
            reconstructed = fake_symmetric(w * scale, group_size) / scale
            error += ((w - reconstructed) @ x.T).square().sum()
        value = error.item()
        if value < best_error:
            best_error, best_scale, best_alpha = value, compact, alpha
    if best_scale is None:
        raise ValueError("Scale search produced no finite candidate")
    return best_scale.pow(strength), {"alpha": best_alpha, "proxy_error": best_error}


@torch.no_grad()
def fold_llama_scales(model, calibrations, group_size=256, strength=1.0):
    """Apply equivalent scales to Llama norm, value and MLP projections.

    The calibration dictionary is updated to match the transformed inputs.
    Grouped-query attention shares each value scale across repeated query heads.
    """
    if getattr(model.config, 'model_type', None) != 'llama':
        raise ValueError("Channel folding currently supports Llama models")
    layers = model.model.layers
    names = {id(module): name for name, module in model.named_modules()}
    config = model.config
    heads, kv_heads = config.num_attention_heads, config.num_key_value_heads
    if heads % kv_heads:
        raise ValueError("Attention heads must be divisible by key/value heads")
    repeats = heads // kv_heads
    for layer in layers:
        attn, mlp = layer.self_attn, layer.mlp
        projections = (attn.q_proj, attn.k_proj, attn.v_proj, attn.o_proj,
                       mlp.gate_proj, mlp.up_proj, mlp.down_proj)
        if not all(isinstance(p, nn.Linear) for p in projections):
            raise ValueError("Expected unfused Llama linear projections")
        if any(names[id(p)] not in calibrations or p.in_features % group_size for p in projections):
            raise ValueError("All Llama projections need calibration and divisible input widths")
        if attn.o_proj.in_features % heads or attn.v_proj.out_features != (
                attn.o_proj.in_features // heads) * kv_heads:
            raise ValueError("Unsupported attention head layout")
        if mlp.up_proj.out_features != mlp.down_proj.in_features:
            raise ValueError("Unsupported MLP layout")

    records = []
    def inputs(projection):
        return calibrations[names[id(projection)]]

    def change_input(projection, scale):
        name = names[id(projection)]
        calibrations[name] = calibrations[name] / scale.float().cpu()

    def scale_output(projection, scale):
        projection.weight.div_(scale[:, None].to(projection.weight))
        if projection.bias is not None:
            projection.bias.div_(scale.to(projection.bias))

    for index, layer in enumerate(layers):
        attn, mlp = layer.self_attn, layer.mlp
        for label, norm, projections in (
            ('qkv', layer.input_layernorm, (attn.q_proj, attn.k_proj, attn.v_proj)),
            ('gate-up', layer.post_attention_layernorm, (mlp.gate_proj, mlp.up_proj)),
        ):
            scale, record = search_scale([p.weight for p in projections], inputs(projections[0]),
                                        group_size, strength)
            scale = scale.to(norm.weight)
            norm.weight.div_(scale)
            if getattr(norm, 'bias', None) is not None:
                norm.bias.div_(scale)
            for p in projections:
                p.weight.mul_(scale.to(p.weight)[None, :])
                change_input(p, scale)
            records.append({"layer": index, "projection": label, **record})

        x = inputs(attn.o_proj)
        head_dim = attn.o_proj.in_features // heads
        stat = x.float().reshape(-1, kv_heads, repeats, head_dim).abs().mean((0, 2)).reshape(-1)
        def expand_values(s):
            return s.reshape(kv_heads, 1, head_dim).expand(-1, repeats, -1).reshape(-1)
        value_scale, record = search_scale([attn.o_proj.weight], x, group_size, strength,
                                           statistic=stat, expand=expand_values)
        value_scale = value_scale.to(attn.v_proj.weight)
        out_scale = expand_values(value_scale)
        scale_output(attn.v_proj, value_scale)
        attn.o_proj.weight.mul_(out_scale.to(attn.o_proj.weight)[None, :])
        change_input(attn.o_proj, out_scale)
        records.append({"layer": index, "projection": 'value-output', **record})

        scale, record = search_scale([mlp.down_proj.weight], inputs(mlp.down_proj),
                                     group_size, strength)
        scale = scale.to(mlp.down_proj.weight)
        scale_output(mlp.up_proj, scale)
        mlp.down_proj.weight.mul_(scale[None, :])
        change_input(mlp.down_proj, scale)
        records.append({"layer": index, "projection": 'down', **record})
        print(f"[Fold scales] {100*(index+1)//len(layers)}% ({index+1}/{len(layers)})", flush=True)
    return records
