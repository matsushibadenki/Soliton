"""Run successive user turns using the local dialogue-tuned PHOTON checkpoint."""

import argparse
from pathlib import Path

import mlx.core as mx
from transformers import AutoTokenizer

from photon import Session
from run import byte_pieces, load

BASE = Path(__file__).resolve().parent / "checkpoints/paper-subword"
CAP = 40


def prompt_text(history, question):
    return history + "User: " + question + "\nAssistant: "


def line(model, tokenizer, pieces, prompt, *, cap=CAP):
    ids = tokenizer.encode(prompt, add_special_tokens=False)
    session = Session(model, ids, "hier", parallel_prefill=True)
    raw = bytearray()
    emitted = 0
    while emitted < cap:
        batch = session.generate(min(4, cap - emitted), parallel_chunks=True)
        emitted += len(batch)
        raw.extend(b"".join(pieces[i] for i in batch))
        if b"\n" in raw:
            break
    return raw.partition(b"\n")[0].decode(errors="replace"), emitted


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("turn", nargs="+", help="User messages in conversation order")
    ap.add_argument("--checkpoint", type=Path, default=BASE / "dialogue.safetensors")
    args = ap.parse_args()
    model, uses_ids = load(args.checkpoint)
    tokenizer = AutoTokenizer.from_pretrained(BASE / "tokenizer", local_files_only=True)
    if not uses_ids or model.config.vocab != len(tokenizer):
        ap.error("Expected a checkpoint for the shared subword tokenizer")
    pieces = byte_pieces(tokenizer)
    model.greedy_chunks = mx.compile(model.greedy_chunks)
    history = ""
    for q in args.turn:
        prompt = prompt_text(history, q)
        reply, _ = line(model, tokenizer, pieces, prompt)
        print(reply, flush=True)
        history = prompt + reply + "\n"


if __name__ == "__main__":
    main()
