"""Qwen-Image FP8 prompt encoding with a tiny, randomly initialized Qwen2.5-VL."""

from unittest.mock import patch

import torch
from transformers import Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration

from musubi_tuner.qwen_image import qwen_image_utils


def test_fp8_text_encoder_matches_bf16_with_fp8_rounded_weights():
    config = Qwen2_5_VLConfig(
        text_config=dict(
            vocab_size=64,
            bos_token_id=0,
            eos_token_id=1,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            rope_scaling={"rope_type": "default", "mrope_section": [1, 1, 2]},
        ),
        vision_config=dict(depth=1, hidden_size=32, intermediate_size=64, num_heads=4, out_hidden_size=32),
    )
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(0)
        reference = Qwen2_5_VLForConditionalGeneration(config).eval().to(torch.float8_e4m3fn)

    # Use the key layout of a Qwen-Image text encoder checkpoint.
    weights = {
        key.replace("model.language_model.", "model.").replace("model.visual.", "visual."): value
        for key, value in reference.state_dict().items()
    }
    with (
        patch.object(qwen_image_utils, "Qwen2_5_VLConfig", return_value=config),
        patch.object(qwen_image_utils.Qwen2Tokenizer, "from_pretrained"),
    ):
        _, encoder = qwen_image_utils.load_qwen2_5_vl("", torch.float8_e4m3fn, "cpu", state_dict=weights)

    # Compare the same FP8-rounded weights with the native decoder running in BF16.
    reference.bfloat16()
    encoder.eval()
    input_ids = torch.tensor([[1, 2, 3, 4]])
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        actual = encoder(input_ids, output_hidden_states=True).hidden_states[-1]
        expected = reference(input_ids, output_hidden_states=True).hidden_states[-1]

    assert encoder.dtype == torch.float8_e4m3fn
    assert encoder.model.language_model.layers[0].self_attn.q_proj.weight.dtype == torch.float8_e4m3fn
    torch.testing.assert_close(actual, expected)
