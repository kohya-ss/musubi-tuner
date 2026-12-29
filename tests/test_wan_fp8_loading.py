"""Regression tests for Wan's unscaled FP8 loader."""

from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Measures peak CUDA memory during Wan loading")
@pytest.mark.parametrize("merge_lora", [False, True])
def test_wan_fp8_load_does_not_materialize_a_full_bf16_checkpoint_on_device(tmp_path, merge_lora):
    from musubi_tuner.wan.modules.model import WanModel, load_wan_model

    # Use several blocks so that staging the largest individual tensor is much
    # smaller than keeping a second full set of weights.
    dims = dict(dim=192, num_heads=3, num_layers=6, ffn_dim=576, freq_dim=32, in_dim=16, out_dim=16, text_len=8, eps=1e-6)
    config = SimpleNamespace(**dims, i2v=False, flf2v=False, v2_2=False)
    weights = WanModel(**dims).to(torch.bfloat16).state_dict()
    path = tmp_path / "wan.safetensors"
    projection = weights["blocks.0.self_attn.q.weight"]
    projection.fill_(1.02)
    save_file(weights, str(path))

    device = torch.device("cuda")
    adapters = None
    if merge_lora:
        # Rounding the base to FP8 first gives 1.0 after this update instead of 1.125.
        down = projection.new_full((1, dims["dim"]), 0.25)
        up = projection.new_full((dims["dim"], 1), 0.25)
        adapters = [{"lora_unet_blocks_0_self_attn_q.lora_down.weight": down, "lora_unet_blocks_0_self_attn_q.lora_up.weight": up}]
        # Compute the reference before measuring so the CUDA BLAS workspace is already allocated.
        projection.add_((up.to(device) @ down.to(device)).cpu())

    torch.cuda.synchronize(device)
    start = torch.cuda.memory_allocated(device)
    torch.cuda.reset_peak_memory_stats(device)
    model = load_wan_model(config, device, str(path), "torch", False, device, torch.float8_e4m3fn, lora_weights_list=adapters)
    torch.cuda.synchronize(device)

    peak = torch.cuda.max_memory_allocated(device) - start
    assert peak < sum(t.nbytes for t in weights.values())
    for name, tensor in model.state_dict().items():
        expected = weights[name].to(device).to(torch.float8_e4m3fn)
        assert tensor.is_cuda and tensor.dtype == expected.dtype
        assert torch.equal(tensor.view(torch.uint8), expected.view(torch.uint8))


def test_wan_fp8_load_rejects_integer_parameters(tmp_path, monkeypatch):
    # The T5 module queries the current device at import time, even for a CPU load.
    if not torch.cuda.is_available():
        monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    from musubi_tuner.wan.modules.model import WanModel, load_wan_model

    dims = dict(dim=32, num_heads=1, num_layers=1, ffn_dim=96, freq_dim=16, in_dim=16, out_dim=16, text_len=8, eps=1e-6)
    config = SimpleNamespace(**dims, i2v=False, flf2v=False, v2_2=False)
    weights = WanModel(**dims).to(torch.bfloat16).state_dict()
    key = "blocks.0.self_attn.q.weight"
    integer_weight = weights.pop(key).to(torch.int8)
    path = tmp_path / "wan-00001-of-00002.safetensors"
    save_file(weights, str(path))
    save_file({key: integer_weight}, str(tmp_path / "wan-00002-of-00002.safetensors"))

    with pytest.raises(RuntimeError, match=key):
        load_wan_model(config, "cpu", str(path), "torch", False, "cpu", torch.float8_e4m3fn)
