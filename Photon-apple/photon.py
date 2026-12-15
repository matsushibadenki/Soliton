"""Two-level PHOTON language model for MLX. Logits at index i predict token i."""
from copy import copy
from dataclasses import dataclass
from math import isfinite
from operator import index

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.base import create_attention_mask
from mlx_lm.models.cache import ConcatenateKVCache, KVCache
from mlx_lm.models.llama import ModelArgs, TransformerBlock


@dataclass(frozen=True)
class Config:
    vocab: int = 256
    width: int = 64
    intermediate: int = 128
    heads: int = 4
    depth: int = 1
    chunk: int = 4
    prefix: int = 2
    aligned_chunks: bool = False

    def __post_init__(self):
        dimensions = (self.vocab, self.width, self.intermediate, self.heads,
                      self.depth, self.chunk, self.prefix)
        if min(dimensions) < 1 or self.width % self.chunk or self.width % (2 * self.heads):
            raise ValueError("Invalid dimension, chunk length or rotary head size")


def paper_config(size):
    width, intermediate, depth = {
        "600m": (1664, 4096, 4), "900m": (1792, 4608, 5), "1.2b": (1920, 5120, 6),
    }[size]
    return Config(32000, width, intermediate, 32, depth)


class Stack(nn.Module):
    def __init__(self, c):
        super().__init__()
        args = ModelArgs("llama", c.width, c.depth, c.intermediate, c.heads, 1e-5, c.vocab)
        self.layers = [TransformerBlock(args) for _ in range(c.depth)]
        self.norm = nn.RMSNorm(c.width, eps=1e-5)

    def __call__(self, x, cache=None):
        mask = create_attention_mask(x, None if cache is None else cache[0])
        for i, layer in enumerate(self.layers):
            x = layer(x, mask, None if cache is None else cache[i])
        return self.norm(x)

    def cache(self, *, local=False):
        kind = ConcatenateKVCache if local else KVCache
        return [kind() for _ in self.layers]


class Photon(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = c = config
        self.input_embedding = nn.Embedding(c.vocab, c.width // c.chunk)
        self.token_embedding = nn.Embedding(c.vocab, c.width)
        self.lower = Stack(c)
        self.token_reconstruction = nn.Linear(c.width, c.width // c.chunk, bias=False)
        self.chunker = nn.Linear(c.width * c.chunk, c.width, bias=False)
        self.upper = Stack(c)
        self.middle_converter = nn.Linear(c.width, c.prefix * c.width, bias=True)
        self.token_converter = nn.Linear(c.width, c.prefix * c.width, bias=True)
        self.middle = Stack(c)
        self.local = Stack(c)
        self.start = 0.02 * mx.random.normal((1, 1, c.width))
        # Keep initialization of the shared layers identical across both layouts.
        lower_start = 0.02 * mx.random.normal((1, 1, c.width))
        if not c.aligned_chunks:
            self.lower_start = lower_start
        self.head = nn.Linear(c.width, c.vocab, bias=False)

    def encode_lower(self, ids, cache=None):
        b = ids.shape[0]
        return self.lower(self.input_embedding(ids).reshape(b, -1, self.config.width), cache)

    def encode_upper(self, lower, cache=None):
        b = lower.shape[0]
        chunks = lower.reshape(b, -1, self.config.width * self.config.chunk)
        return self.upper(self.chunker(chunks), cache)

    def prefix_vectors(self, converter, context):
        return converter(context).reshape(-1, self.config.prefix, self.config.width)

    def reconstruct(self, previous):
        # Decode all independent meta-contexts as one batch, autoregressing within each.
        c = self.config
        cache = self.middle.cache(local=True)
        hidden = self.middle(self.prefix_vectors(self.middle_converter, previous), cache)[:, -1:]
        states = [hidden]
        for _ in range(1, c.chunk):
            hidden = self.middle(hidden, cache)
            states.append(hidden)
        return mx.concatenate(states, axis=1).reshape(previous.shape[0], -1, c.width)

    def sample_chunks(self, conditions, select):
        """Decode independent chunks from their causal prefixes, one column per step."""
        cache = self.local.cache(local=True)
        hidden = self.local(self.prefix_vectors(self.token_converter, conditions), cache)[:, -1]
        columns = []
        for position in range(self.config.chunk):
            tokens = select(self.head(hidden))
            columns.append(tokens)
            if position + 1 < self.config.chunk:
                hidden = self.local(self.token_embedding(tokens[:, None]), cache)[:, -1]
        return mx.stack(columns, axis=1)

    def greedy_chunks(self, conditions):
        return self.sample_chunks(conditions, lambda logits: mx.argmax(logits, axis=-1))

    def next_aligned_block(self, ids):
        """Greedy next meta-context after complete blocks, without a continuation cache."""
        c = self.config
        block = c.chunk ** 2
        if not ids.shape[1] or ids.shape[1] % block:
            raise ValueError("Expected a prompt ending on a meta-context boundary")
        upper = self.encode_upper(self.encode_lower(ids))
        if c.aligned_chunks:
            conditions = self.reconstruct(upper[:, -1:])
        else:
            # Local chunk zero uses the previous reconstruction's last row.
            # Reconstruct both top-level positions in one batched call.
            last_two = upper[:, -2:]
            if upper.shape[1] == 1:
                start = mx.broadcast_to(self.start, (ids.shape[0], 1, c.width))
                last_two = mx.concatenate([start, last_two], axis=1)
            rebuilt = self.reconstruct(last_two)
            conditions = rebuilt[:, c.chunk - 1 : 2 * c.chunk - 1]
        tokens = self.sample_chunks(conditions, lambda logits: mx.argmax(logits, axis=-1))
        return tokens.reshape(ids.shape[0], block)

    def chunk_conditions(self, rebuilt, preceding):
        # All positions in rebuilt depend only on preceding complete meta-contexts.
        # An aligned model can use the prediction for the current chunk immediately.
        if self.config.aligned_chunks:
            return rebuilt
        start = mx.broadcast_to(preceding, (rebuilt.shape[0], 1, self.config.width))
        return mx.concatenate([start, rebuilt[:, :-1]], axis=1)

    def forward(self, ids):
        c = self.config
        b, length = ids.shape
        if length < 1 or length % (c.chunk ** 2):
            raise ValueError("Training sequence must contain whole meta-contexts")
        lower = self.encode_lower(ids)
        upper = self.encode_upper(lower)
        previous = mx.concatenate([mx.broadcast_to(self.start, (b, 1, c.width)), upper[:, :-1]], axis=1)
        rebuilt = self.reconstruct(previous)
        conditions = self.chunk_conditions(rebuilt, getattr(self, "lower_start", None))
        prefixes = self.prefix_vectors(self.token_converter, conditions)
        tokens = self.token_embedding(ids).reshape(-1, c.chunk, c.width)
        inputs = mx.concatenate([prefixes, tokens[:, :-1]], axis=1)
        decoded = self.local(inputs)[:, c.prefix - 1:].reshape(b, length, c.width)
        return self.head(decoded), rebuilt, lower, decoded

    def __call__(self, ids):
        return self.forward(ids)[0]

    def loss(self, ids, alpha=0.1):
        if ids.shape[1] < 2:
            raise ValueError("Next-token loss requires two or more tokens")
        logits, rebuilt, lower, decoded = self.forward(ids)
        token_loss = nn.losses.cross_entropy(logits[:, 1:], ids[:, 1:], reduction="mean")
        if alpha == 0:
            return token_loss

        def distance(predicted, target):
            # The norm stabilizer underflows in FP16 at a zero reconstruction.
            predicted = predicted.astype(mx.float32)
            target = target.astype(mx.float32)
            a = mx.sqrt(mx.sum(mx.square(predicted), axis=-1) + 1e-8)
            b = mx.sqrt(mx.sum(mx.square(target), axis=-1) + 1e-8)
            return (1 - (predicted * target).sum(-1) / mx.maximum(a * b, 1e-8)).mean()
        reconstruction = distance(rebuilt, lower) + distance(self.token_reconstruction(decoded), self.input_embedding(ids))
        return token_loss + alpha * reconstruction


class DialoguePrefix:
    """One conversation's last complete HierGen input blocks, before generation."""

    def __init__(self, model):
        self.model = model
        self.ids = []
        self.lower = []
        self.upper = []
        self.last = None

    def prefill(self, prompt, end):
        m = self.model
        length = len(self.ids)
        if length and length <= end and prompt[:length] == self.ids:
            # These caches append by concatenation. A private cache object can
            # advance without changing the arrays or offsets of the snapshot.
            lower = [copy(cache) for cache in self.lower]
            upper = [copy(cache) for cache in self.upper]
            last = self.last
        else:
            length = 0
            lower = m.lower.cache(local=True)
            upper = m.upper.cache(local=True)
            last = None
        if length < end:
            ids = mx.array([prompt[length:end]])
            encoded = m.encode_upper(m.encode_lower(ids, lower), upper)
            if not m.config.aligned_chunks and encoded.shape[1] == 1 and last is not None:
                encoded = mx.concatenate([last[:, -1:], encoded], axis=1)
            last = encoded[:, -2:]
            self.ids = prompt[:end]
            self.lower = [copy(cache) for cache in lower]
            self.upper = [copy(cache) for cache in upper]
            self.last = last
        return lower, upper, last


class Session:
    """One request owns all mutable caches. Prefill can end inside either chunk."""
    def __init__(self, model, prompt=(), mode="hier", *, compile_greedy=False, parallel_prefill=False, prefix_cache=None):
        if mode not in ("hier", "rec"):
            raise ValueError("Expected hier or rec")
        self.model = model
        self.recursive = mode == "rec"
        c = model.config
        aligned = len(prompt) // (c.chunk ** 2) * c.chunk ** 2
        top = model.start
        self.previous_lower = getattr(model, "lower_start", None)
        if prefix_cache is not None:
            if self.recursive or prefix_cache.model is not model:
                raise ValueError("Dialogue prefix requires the same HierGen model")
            self.lower_cache, self.upper_cache, upper = prefix_cache.prefill(prompt, aligned)
        else:
            self.lower_cache = None if self.recursive else model.lower.cache()
            self.upper_cache = model.upper.cache()
            if aligned:
                ids = mx.array(prompt[:aligned]).reshape(1, -1)
                lower = model.encode_lower(ids, self.lower_cache)
                upper = model.encode_upper(lower, self.upper_cache)
        if aligned:
            if not c.aligned_chunks:
                predecessor = upper[:, -2:-1] if upper.shape[1] > 1 else model.start
                self.previous_lower = model.reconstruct(predecessor)[:, -1:]
            top = upper[:, -1:]
        tail = prompt[aligned:]
        batch_tail = parallel_prefill and len(tail) > 1 and model.start.dtype == mx.float32
        self._begin(top, prepare_local=not batch_tail)
        if batch_tail:
            self._prefill_tail(tail)
        else:
            for token in tail:
                self.consume(token)
        if self.recursive:
            # Share the decoder tensors; a standalone session can release its prefill model.
            self.model = copy(model)
            del self.model.lower, self.model.input_embedding, self.model.token_reconstruction
        # Compile against the resident decoder after releasing prefill-only modules.
        greedy_chunks = self.model.greedy_chunks
        self.greedy_chunks = mx.compile(greedy_chunks) if compile_greedy else greedy_chunks

    def _begin(self, top, *, prepare_local=True):
        self.rebuilt = self.model.reconstruct(top)
        self.conditions = self.model.chunk_conditions(self.rebuilt, self.previous_lower)
        self.encoded = []
        self.group = 0
        if prepare_local:
            self._begin_local()

    def _prefill_tail(self, tail):
        # Complete lower chunks need encoder states only. The last local cache
        # needs the causal prefix and the teacher-forced tokens within its chunk.
        m, c = self.model, self.model.config
        if any(not 0 <= token < c.vocab for token in tail):
            raise ValueError("Token outside vocabulary")
        self.group = len(tail) // c.chunk
        end = self.group * c.chunk
        if end and not self.recursive:
            self.encoded.append(m.encode_lower(mx.array([list(tail[:end])]), self.lower_cache))
        self._begin_local(tail[end:])

    def _begin_local(self, tail=()):
        m = self.model
        self.local_cache = m.local.cache(local=True)
        self.tokens = [mx.array([token]) for token in tail]
        prefix = m.prefix_vectors(m.token_converter, self.conditions[:, self.group:self.group + 1])
        if self.tokens:
            prefix = mx.concatenate([prefix, m.token_embedding(mx.stack(self.tokens, axis=1))], axis=1)
        self.logits = m.head(m.local(prefix, self.local_cache)[:, -1])

    def consume(self, token):
        m = self.model
        if not 0 <= token < m.config.vocab:
            raise ValueError("Token outside vocabulary")
        self._consume_token(mx.array([token]))

    def _consume_token(self, token):
        m = self.model
        self.tokens.append(token)
        if len(self.tokens) < m.config.chunk:
            x = m.token_embedding(token.reshape(1, 1))
            self.logits = m.head(m.local(x, self.local_cache)[:, -1])
            return
        if not self.recursive:
            self.encoded.append(m.encode_lower(mx.stack(self.tokens, axis=1), self.lower_cache))
        self.group += 1
        if self.group == m.config.chunk:
            self.previous_lower = self.rebuilt[:, -1:]
            summary = self.rebuilt if self.recursive else mx.concatenate(self.encoded, axis=1)
            self._begin(m.encode_upper(summary, self.upper_cache))
        else:
            self._begin_local()

    def generate(self, count, temperature=0.0, *, parallel_chunks=False):
        """Generate full meta-contexts in parallel across chunks, streaming the edges."""
        count = index(count)
        if count < 0 or not isfinite(temperature) or temperature < 0:
            raise ValueError("Invalid output length or temperature")

        def sample(logits):
            if temperature:
                return mx.random.categorical(logits / temperature)
            return mx.argmax(logits, axis=-1)

        result = []
        m = self.model
        c = m.config
        # Keep generated IDs on the device between dependent steps. Bound the
        # lazy graph even for a caller requesting a very long continuation.
        pending = []
        pending_count = 0
        remaining = count
        block_size = c.chunk**2
        while remaining:
            if parallel_chunks and not (self.group or self.tokens) and remaining >= block_size:
                chunks = (m.sample_chunks(self.conditions, sample) if temperature
                          else self.greedy_chunks(self.conditions))
                ids = chunks.reshape(-1)
                remaining -= block_size
                self._consume_block(ids[None, :], prepare_local=remaining < block_size)
            else:
                ids = sample(self.logits)
                self._consume_token(ids)
                remaining -= 1
            pending.append(ids)
            pending_count += ids.size
            if pending_count >= 32 or not remaining:
                result.extend(mx.concatenate(pending).tolist())
                pending.clear()
                pending_count = 0
        return result

    def _consume_block(self, block, *, prepare_local=True):
        m = self.model
        summary = self.rebuilt if self.recursive else m.encode_lower(block, self.lower_cache)
        self.previous_lower = self.rebuilt[:, -1:]
        self._begin(m.encode_upper(summary, self.upper_cache), prepare_local=prepare_local)
