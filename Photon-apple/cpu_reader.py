"""Greedy CPU inference for Soliton's bundled two-level PHOTON reader."""

import json
from types import SimpleNamespace

import torch
from safetensors import safe_open
from torch.nn import functional as F


class CpuReader:
    def __init__(self, path):
        with safe_open(path, framework="pt", device="cpu") as source:
            meta = source.metadata()
            if meta["format"] != "photon-apple-v1" or meta["encoding"] != "utf8":
                raise ValueError("Expected a UTF-8 PHOTON checkpoint")
            self.config = SimpleNamespace(**json.loads(meta["config"]))
            self.weights = {
                key: source.get_tensor(key).float() for key in source.keys()
            }
        dim = self.config.width // self.config.heads
        self.frequencies = 10000.0 ** (-torch.arange(0, dim, 2).float() / dim)

    def linear(self, x, name):
        return F.linear(
            x, self.weights[name + ".weight"], self.weights.get(name + ".bias")
        )

    def norm(self, x, name):
        return F.rms_norm(x, (x.shape[-1],), self.weights[name + ".weight"], eps=1e-5)

    def stack(self, name, x, cache):
        n, width = x.shape
        for layer in range(self.config.depth):
            key = f"{name}.layers.{layer}."
            h = self.norm(x, key + "input_layernorm")
            attn = key + "self_attn."

            def project(projection):
                return (
                    self.linear(h, attn + projection)
                    .reshape(n, self.config.heads, -1)
                    .transpose(0, 1)
                )

            q, k, v = project("q_proj"), project("k_proj"), project("v_proj")
            old = cache.get(layer)
            offset = old[0].size(1) if old is not None else 0
            angles = torch.arange(offset, offset + n)[:, None] * self.frequencies
            cos, sin = torch.cos(angles), torch.sin(angles)

            def rotate(t):
                a, b = t.chunk(2, dim=-1)
                return torch.cat((a * cos - b * sin, a * sin + b * cos), dim=-1)

            q, k = rotate(q), rotate(k)
            if old is not None:
                k, v = torch.cat((old[0], k), dim=1), torch.cat((old[1], v), dim=1)
            cache[layer] = k, v
            # Cached increments may include a whole meta-context. Each query can
            # attend to its prefix and only the earlier positions of this increment.
            mask = None
            if offset and n > 1:
                mask = torch.ones(n, k.size(1), dtype=torch.bool).tril(diagonal=offset)
            out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=mask, is_causal=n > 1 and not offset
            )
            x = x + self.linear(out.transpose(0, 1).reshape(n, width), attn + "o_proj")
            h = self.norm(x, key + "post_attention_layernorm")
            gate = F.silu(self.linear(h, key + "mlp.gate_proj"))
            x = x + self.linear(
                gate * self.linear(h, key + "mlp.up_proj"), key + "mlp.down_proj"
            )
        return self.norm(x, name + ".norm")

    def reconstruct(self, top):
        c = self.config
        cache = {}
        h = self.stack(
            "middle",
            self.linear(top, "middle_converter").reshape(c.prefix, c.width),
            cache,
        )[-1:]
        states = [h]
        for _ in range(1, c.chunk):
            h = self.stack("middle", h, cache)
            states.append(h)
        return torch.cat(states)

    @torch.inference_mode()
    def reading_line(self, prompt, limit):
        c, weights = self.config, self.weights
        if not prompt or len(prompt) % (c.chunk**2):
            raise ValueError("Expected an aligned reading prompt")
        lower_cache, upper_cache = {}, {}

        def encode(ids):
            x = weights["input_embedding.weight"][list(ids)].reshape(-1, c.width)
            lower = self.stack("lower", x, lower_cache)
            x = self.linear(lower.reshape(-1, c.chunk * c.width), "chunker")
            return self.stack("upper", x, upper_cache)

        upper = encode(prompt)
        aligned = getattr(c, "aligned_chunks", False)
        if not aligned:
            prev = upper[-2] if len(upper) > 1 else weights["start"]
            condition = self.reconstruct(prev)[-1]
        top = upper[-1]
        output = bytearray()
        while len(output) < limit:
            rebuilt = self.reconstruct(top)
            block = []
            for group in range(c.chunk):
                if aligned:
                    condition = rebuilt[group]
                local = {}
                x = self.linear(condition, "token_converter").reshape(c.prefix, c.width)
                for _ in range(c.chunk):
                    hidden = self.stack("local", x, local)[-1]
                    token = int(self.linear(hidden, "head").argmax())
                    if token == 10:
                        return bytes(output)
                    output.append(token)
                    if len(output) == limit:
                        return bytes(output)
                    block.append(token)
                    x = weights["token_embedding.weight"][token : token + 1]
                condition = rebuilt[group]
            top = encode(block)[-1]
        return bytes(output)
