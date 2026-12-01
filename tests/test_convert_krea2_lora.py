import pytest
import torch

from musubi_tuner.convert_lora import convert_from_diffusers, convert_to_diffusers


@pytest.mark.parametrize("block", ["layerwise_blocks", "refiner_blocks"])
def test_krea2_text_fusion_name_and_scaled_delta(block):
    path = f"txtfusion.{block}.1.attn.wq"
    name = "lora_unet_" + path.replace(".", "_")
    down = torch.ones(4, 3)
    up = torch.full((2, 4), 2.0)
    adapter = {name + ".lora_down.weight": down, name + ".lora_up.weight": up, name + ".alpha": torch.tensor(1)}
    converted = convert_to_diffusers("lora_unet_", None, adapter)
    target = "diffusion_model." + path
    assert target + ".lora_A.weight" in converted, "converter split a Krea2 module name"
    delta = converted[target + ".lora_B.weight"] @ converted[target + ".lora_A.weight"]
    torch.testing.assert_close(delta, up @ down / 4)
    restored = convert_from_diffusers("lora_unet_", converted)
    assert set(restored) == set(adapter)
    torch.testing.assert_close(restored[name + ".lora_up.weight"] @ restored[name + ".lora_down.weight"], delta)
