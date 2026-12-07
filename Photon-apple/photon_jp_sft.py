"""Offline supervised tuning and held-out chat evaluation of PHOTON-JP 250M."""
import argparse
import hashlib
import json
import math
import random
import resource
import sys
import time
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import nn
from torch.nn.utils import parametrize

from qualify_photon_jp import (
    BASE_REVISION, BASE_SHA256, SCALA_REVISION, PlainTranscript, load_model,
    model_generator, verify_inputs,
)

HERE = Path(__file__).resolve().parent
TRAIN = HERE / "sft_training.json"
HOLDOUT = HERE / "sft_holdout.json"
RANK = 16


class LowRankUpdate(nn.Module):
    """Rank-16 additive update with unit scale on a frozen projection."""
    def __init__(self, weight):
        super().__init__()
        self.down = nn.Parameter(torch.empty(RANK, weight.shape[1]))
        self.up = nn.Parameter(torch.zeros(weight.shape[0], RANK))
        nn.init.kaiming_uniform_(self.down, a=math.sqrt(5))

    def forward(self, weight):
        return weight + (self.up @ self.down).to(weight.dtype)


def projections(model):
    # GQA uses explicit Q/V/O projections. The upper encoder uses MLA.
    for name, layer in model.named_modules():
        if name.endswith((".attn.wq", ".attn.wv", ".attn.wo")) and isinstance(layer, nn.Linear):
            yield name, layer


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def train(model, transcript, adapter_path):
    # The base and routing statistics stay fixed; eval() leaves autograd on.
    model.float().eval().requires_grad_(False)
    updates = {}
    for name, layer in list(projections(model)):
        update = LowRankUpdate(layer.weight)
        parametrize.register_parametrization(layer, "weight", update)
        updates[name] = update
    parameters = [p for update in updates.values() for p in update.parameters()]
    optimizer = torch.optim.AdamW(parameters, lr=0.001, weight_decay=0.01)
    examples = []
    for lang, dialogs in json.loads(TRAIN.read_text()).items():
        for q1, a1, q2, a2 in dialogs:
            history = []
            for question, answer in ((q1, a1), (q2, a2)):
                history.append(dict(role="user", content=question))
                prefix = transcript.prompt(history, lang)
                target = transcript.tokenizer.encode(answer, add_special_tokens=False) + list(transcript.stops)
                examples.append((prefix, target))
                history.append(dict(role="assistant", content=answer))
    pad_id = transcript.tokenizer.get_vocab()["<PAD|LLM-jp>"]
    rng = random.Random(42)
    train_log = []
    for epoch in range(4):
        rng.shuffle(examples)
        total_loss, token_count = 0.0, 0
        for start in range(0, len(examples), 3):
            batch = examples[start:start + 3]
            length = max(len(p) + len(t) for p, t in batch)
            if length > model.cfg.max_seq_len:
                raise ValueError("Training example exceeds model context")
            ids = torch.full((len(batch), length), pad_id)
            labels = torch.full_like(ids, -100)
            for row, (prefix, target) in enumerate(batch):
                end = len(prefix) + len(target)
                ids[row, :end] = torch.tensor(prefix + target)
                labels[row, len(prefix):end] = torch.tensor(target)
            optimizer.zero_grad(set_to_none=True)
            # SCALA's hierarchy already shifts its conditioning, so targets
            # align with the input positions. Supervise only the answer and EOS.
            loss = model(ids, labels=labels, return_logits=False).loss_token
            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
            optimizer.step()
            n = sum(len(target) for _, target in batch)
            total_loss += loss.item() * n
            token_count += n
        train_log.append(total_loss / token_count)
        print(f"epoch {epoch + 1}: {train_log[-1]:.4f}", file=sys.stderr, flush=True)
    tensors = {f"{name}.{key}": param.detach().contiguous()
               for name, update in updates.items() for key, param in update.named_parameters()}
    save_file(tensors, str(adapter_path), metadata={"base_revision": BASE_REVISION, "rank": str(RANK),
              "training_sha256": file_hash(TRAIN), "source_revision": SCALA_REVISION})
    return dict(examples=len(examples), trainable_parameters=sum(p.numel() for p in parameters),
                epochs=4, batch_size=3, lr=0.001, seed=42, training_dtype="float32",
                supervised_tokens_per_epoch=token_count,
                mean_answer_loss=train_log, training_sha256=file_hash(TRAIN))


def apply_adapter(model, path):
    layers = dict(projections(model))
    with safe_open(path, framework="pt") as adapter:
        meta = adapter.metadata() or {}
        if meta.get("base_revision") != BASE_REVISION or meta.get("source_revision") != SCALA_REVISION:
            raise ValueError("Adapter does not match this base and runtime")
        if set(adapter.keys()) != {f"{name}.{key}" for name in layers for key in ("up", "down")}:
            raise ValueError("Adapter projections do not match")
        for name, layer in layers.items():
            down, up = (adapter.get_tensor(f"{name}.{key}") for key in ("down", "up"))
            if down.shape != (RANK, layer.in_features) or up.shape != (layer.out_features, RANK):
                raise ValueError(f"Unexpected adapter dimensions for {name}")
            # Merge in the training dtype, then round once for BF16 inference.
            merged = layer.weight.detach().float() + up @ down
            layer.weight = nn.Parameter(merged.to(layer.weight.dtype), requires_grad=False)


def evaluate(model, transcript):
    generate = model_generator(model, transcript.stops)
    turns = []
    for lang, tasks in json.loads(HOLDOUT.read_text()).items():
        for case, (first, follow, rubric, expected) in enumerate(tasks, 1):
            history = []
            for question, criterion in ((first, rubric), (follow, expected)):
                history.append(dict(role="user", content=question))
                prompt = transcript.prompt(history, lang)
                start = time.monotonic()
                ids = generate(prompt, 96)
                stop = "length"
                for i, token in enumerate(ids):
                    if token in transcript.stops:
                        ids, stop = ids[:i + 1], "eos"
                        break
                answer = transcript.final_text(ids)
                turns.append(dict(language=lang, case=case, question=question, criterion=criterion,
                                  answer=answer, tokens=len(ids), stop=stop,
                                  elapsed_s=round(time.monotonic() - start, 3)))
                history.append(dict(role="assistant", content=answer))
    return dict(holdout_sha256=file_hash(HOLDOUT), output_budget=96, greedy=True, turns=turns)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("train", "evaluate"))
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("scala", type=Path)
    parser.add_argument("--adapter", type=Path)
    args = parser.parse_args()
    if args.mode == "train" and (not args.adapter or args.adapter.exists()):
        parser.error("Training requires a new adapter output path")
    torch.manual_seed(42)
    torch.set_num_threads(4)
    verify_inputs(args.checkpoint, args.scala, BASE_SHA256)
    model = load_model(args.checkpoint, args.scala)
    transcript = PlainTranscript(args.checkpoint)
    start = time.monotonic()
    if args.mode == "train":
        result = train(model, transcript, args.adapter)
    else:
        if args.adapter:
            apply_adapter(model, args.adapter)
        result = evaluate(model, transcript)
    result.update(base=BASE_REVISION, source=SCALA_REVISION, torch=str(torch.__version__),
                  device="cpu", elapsed_s=round(time.monotonic() - start, 3),
                  adapter_sha256=file_hash(args.adapter) if args.adapter else None)
    if sys.platform == "darwin":
        result["peak_resident_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
