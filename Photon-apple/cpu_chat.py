"""Offline Transformers CPU backend, including Soliton's affine 4-bit Gemma 2."""

from pathlib import Path

import torch
from safetensors import safe_open
from tokenizers.decoders import DecodeStream
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

LOCAL = {"local_files_only": True, "trust_remote_code": False}


def configuration(folder):
    config = AutoConfig.from_pretrained(folder, **LOCAL)
    if type(config) not in AutoModelForCausalLM._model_mapping:
        raise ValueError("Expected a built-in Transformers text model")
    quant = getattr(config, "quantization", None)
    if getattr(config, "quantization_config", None) or (
        quant is not None
        and (
            config.model_type != "gemma2"
            or quant != {"bits": 4, "group_size": 64}
            or not (Path(folder) / "model.safetensors").is_file()
        )
    ):
        raise ValueError("Unsupported quantization for CPU chat")
    return config


def tokenizer_for(folder):
    tokenizer = AutoTokenizer.from_pretrained(folder, use_fast=True, **LOCAL)
    if not tokenizer.is_fast or not tokenizer.chat_template:
        raise ValueError("CPU chat needs a local fast tokenizer with a chat template")
    return tokenizer


def unpack(packed, scales, biases):
    # Each U32 stores eight affine values in least-significant-nibble-first order.
    shifts = torch.arange(0, 32, 4, dtype=torch.int32)
    values = (packed.view(torch.int32).unsqueeze(-1) >> shifts) & 15
    return (
        values.reshape(*scales.shape, 64) * scales.float().unsqueeze(-1)
        + biases.float().unsqueeze(-1)
    ).flatten(1)


@torch.inference_mode()
def load(folder):
    config = configuration(folder)
    tokenizer = tokenizer_for(folder)
    if not getattr(config, "quantization", None):
        model, info = AutoModelForCausalLM.from_pretrained(
            folder,
            use_safetensors=True,
            dtype="auto",
            output_loading_info=True,
            **LOCAL,
        )
        if any(
            info.get(key)
            for key in (
                "missing_keys",
                "unexpected_keys",
                "mismatched_keys",
                "error_msgs",
            )
        ):
            raise ValueError(
                "The local weights do not match the CPU model architecture"
            )
    else:
        # Allocate just the final CPU model and unpack each tensor in row blocks.
        from transformers.modeling_utils import no_init_weights

        with no_init_weights():
            model = AutoModelForCausalLM.from_config(
                config, dtype=torch.bfloat16, attn_implementation="eager"
            )
        model.tie_weights()
        with safe_open(
            Path(folder) / "model.safetensors", framework="pt", device="cpu"
        ) as weights:
            remaining = set(weights.keys())
            for name, param in model.named_parameters():
                remaining.remove(name)
                source = weights.get_slice(name)
                if source.get_dtype() != "U32":
                    value = weights.get_tensor(name)
                    if value.shape != param.shape:
                        raise ValueError(f"Unexpected tensor shape for {name}")
                    param.copy_(value)
                    continue
                stem = name.removesuffix(".weight")
                scales, biases = [
                    weights.get_slice(stem + suffix)
                    for suffix in (".scales", ".biases")
                ]
                remaining.difference_update((stem + ".scales", stem + ".biases"))
                rows, width = param.shape
                if (
                    source.get_shape() != [rows, width // 8]
                    or scales.get_shape() != [rows, width // 64]
                    or biases.get_shape() != scales.get_shape()
                ):
                    raise ValueError(f"Unexpected affine layout for {name}")
                for start in range(0, rows, 256):
                    block = slice(start, min(start + 256, rows))
                    param[block].copy_(
                        unpack(source[block], scales[block], biases[block])
                    )
            if remaining:
                raise ValueError("Unexpected tensors in the quantized checkpoint")
    return model.eval(), tokenizer


@torch.inference_mode()
def generate(model, tokenizer, ids, limit, temperature, emit):
    decoder = DecodeStream(skip_special_tokens=True)
    count = 0
    last = None

    class Stream:
        def put(self, batch):
            nonlocal count, last
            if batch.ndim == 2:  # Initial prompt
                return
            last = batch.item()
            count += 1
            emit(decoder.step(tokenizer.backend_tokenizer, last) or "", count, None)

        def end(self):
            pass

    sampling = {"do_sample": temperature > 0}
    if temperature > 0:
        sampling["temperature"] = temperature
    eos = model.generation_config.eos_token_id
    model.generate(
        torch.tensor([ids]),
        attention_mask=torch.ones(1, len(ids), dtype=torch.long),
        max_new_tokens=limit,
        streamer=Stream(),
        pad_token_id=tokenizer.pad_token_id,
        **sampling,
    )
    stopped = last in (eos if isinstance(eos, list) else [eos])
    emit("", count, "stop" if stopped or count < limit else "length")
