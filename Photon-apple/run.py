"""Train and run PHOTON checkpoints or extract a stated measurement from a document."""
import argparse
from dataclasses import asdict, replace
import json
import math
import os
from pathlib import Path
import tempfile


def byte_pieces(tokenizer):
    # Invert the ByteLevel alphabet so a partial UTF-8 character still counts
    # as its original bytes, even when generation stops in the middle of it.
    direct = [*range(33, 127), *range(161, 173), *range(174, 256)]
    escaped = [i for i in range(256) if i not in direct]
    inverse = {chr(i): i for i in direct}
    inverse.update({chr(256 + j): i for j, i in enumerate(escaped)})
    return [
        bytes(inverse[c] for c in tokenizer.convert_ids_to_tokens(i))
        for i in range(len(tokenizer))
    ]


def token_ids(text, use_ids, vocab):
    ids = [int(n) for n in text.split()] if use_ids else list(text.encode())
    if any(n < 0 or n >= vocab for n in ids):
        raise ValueError("Token outside checkpoint vocabulary")
    return ids


def save(model, path, use_ids):
    import mlx.core as mx
    from mlx.utils import tree_flatten

    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".safetensors", delete=False) as f:
        temp = Path(f.name)
    try:
        mx.save_safetensors(str(temp), dict(tree_flatten(model.parameters())), metadata={
            "format": "photon-apple-v1", "config": json.dumps(asdict(model.config)),
            "encoding": "ids" if use_ids else "utf8",
        })
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def load(path):
    import mlx.core as mx
    from photon import Config, Photon

    weights, meta = mx.load(str(path), return_metadata=True)
    if meta.get("format") != "photon-apple-v1" or meta.get("encoding") not in ("ids", "utf8"):
        raise ValueError("Unsupported checkpoint format")
    model = Photon(Config(**json.loads(meta["config"])))
    model.load_weights(list(weights.items()), strict=True)
    return model, meta["encoding"] == "ids"


def train(args):
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    import numpy as np
    from photon import Config, Photon, paper_config

    c = Config() if args.size == "tiny" else paper_config(args.size)
    c = replace(c, chunk=args.chunk, aligned_chunks=args.aligned_chunks)
    length = args.length
    if args.warmup < 0 or length < 2 or length % c.chunk**2 or args.steps < 1 or args.batch < 1:
        raise ValueError("Use positive steps and batch, and a length divisible by the meta-context size")
    if not math.isfinite(args.alpha) or args.alpha < 0 or not math.isfinite(args.rate) or args.rate <= 0:
        raise ValueError("Expected a nonnegative loss weight and positive learning rate")
    if args.corpus.suffix == ".npy":
        if not args.ids:
            raise ValueError("Use --ids for pre-tokenized .npy input")
        data = np.load(args.corpus, mmap_mode="r", allow_pickle=False)
        if data.ndim != 1 or data.dtype.kind not in "iu":
            raise ValueError("Expected a one-dimensional integer token array")
    else:
        data = np.asarray(token_ids(args.corpus.read_text(encoding="utf8"), args.ids, c.vocab))
    if len(data) < length:
        raise ValueError("Corpus shorter than the training sequence")
    model = Photon(c)
    schedule = optim.linear_schedule(0, args.rate, args.warmup) if args.warmup else args.rate
    optimizer = optim.Adam(learning_rate=schedule)
    grad = nn.value_and_grad(model, lambda m, x: m.loss(x, args.alpha))
    rng = np.random.default_rng(args.seed)
    windows = len(data) // length
    steps = math.ceil(windows / args.batch) if args.epoch else args.steps
    for step in range(steps):
        if args.epoch:
            first = step * args.batch
            starts = np.arange(first, min(first + args.batch, windows)) * length
        else:
            starts = rng.integers(0, len(data) - length + 1, size=args.batch)
        batch = data[starts[:, None] + np.arange(length)]
        if batch.min() < 0 or batch.max() >= c.vocab:
            raise ValueError("Token outside vocabulary")
        loss, gradients = grad(model, mx.array(batch.astype(np.int32)))
        optimizer.update(model, gradients)
        mx.eval(model.parameters(), optimizer.state, loss)
        value = loss.item()
        if not math.isfinite(value):
            raise ValueError("Non-finite training loss")
        if step == 0 or step + 1 == steps:
            print(f"step {step + 1} loss {value:.5f}")
    save(model, args.checkpoint, args.ids)


def assistant_prompt(body, lang, block_size=16):
    """Render the dispatch checkpoint's reading template without modifying the document."""
    if lang not in ("en", "ja", "zh") or block_size < 1:
        raise ValueError("Invalid reading language or block size")
    suffix = f"\n[assistant response, language={lang}]\n"
    # Prepared prompts can be supplied again, including after prefixing a header.
    # All original content before the marker (including whitespace) is retained.
    for previous_lang in ("en", "ja", "zh"):
        previous = f"\n[assistant response, language={previous_lang}]\n"
        if body.endswith(previous):
            body = body[:-len(previous)]
            break
    return body + " " * (-len((body + suffix).encode()) % block_size) + suffix


def generate_reading_line(session, count, temperature=0.0, *, parallel_chunks=False):
    """Read a single answer from a disposable, block-aligned reading session."""
    block = session.model.config.chunk**2
    output = bytearray()
    for offset in range(0, count, block):
        batch = bytes(session.generate(min(block, count - offset), temperature,
                                       parallel_chunks=parallel_chunks))
        head, newline, _ = batch.partition(b"\n")
        output.extend(head)
        if newline:
            break
    return bytes(output)


def generate(args):
    from photon import Session

    model, use_ids = load(args.checkpoint)
    count = args.tokens
    if count is None:
        count = 64 if args.reading_language else 32
    if count < 0 or not math.isfinite(args.temperature) or args.temperature < 0:
        raise ValueError("Invalid output length or temperature")
    tokenizer = None
    text = args.prompt
    if args.reading_language:
        if use_ids:
            raise ValueError("The reading template requires a UTF-8 byte checkpoint")
        if not text.endswith("\n"):
            text += "\n"
        text = assistant_prompt(text, args.reading_language, model.config.chunk**2)
    if args.tokenizer:
        if not use_ids:
            raise ValueError("A UTF-8 byte checkpoint uses its built-in encoding")
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
        prompt = tokenizer.encode(args.prompt, add_special_tokens=False)
        if len(tokenizer) != model.config.vocab or any(i < 0 or i >= model.config.vocab for i in prompt):
            raise ValueError("Tokenizer vocabulary size or IDs do not match the checkpoint")
    else:
        prompt = token_ids(text, use_ids, model.config.vocab)
    if args.compile_greedy and (not args.parallel_chunks or args.temperature):
        raise ValueError("--compile-greedy requires --parallel-chunks and temperature zero")
    session = Session(model, prompt, args.mode, compile_greedy=args.compile_greedy,
                      parallel_prefill=args.parallel_chunks and not args.temperature)
    del model
    if args.reading_language:
        output = generate_reading_line(session, count, args.temperature, parallel_chunks=args.parallel_chunks)
        print(output.decode("utf8", errors="replace"))
        return
    result = session.generate(count, args.temperature, parallel_chunks=args.parallel_chunks)
    if tokenizer:
        print(tokenizer.decode(result))
    elif use_ids:
        print(" ".join(map(str, result)))
    else:
        print(bytes(result).decode("utf8", errors="replace"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    reader = commands.add_parser("read-number", help="Copy a stated measurement and cite its source")
    reader.add_argument("document", type=Path, help="UTF-8 document")
    reader.add_argument("--question", required=True)
    reader.add_argument("--unit", choices=("percent", "seconds"), required=True)
    train_parser = commands.add_parser("train")
    train_parser.add_argument("corpus", type=Path)
    train_parser.add_argument("--ids", action="store_true", help="Use whitespace-separated integer token IDs")
    train_parser.add_argument("--size", choices=("tiny", "600m", "900m", "1.2b"), default="tiny")
    train_parser.add_argument("--epoch", action="store_true", help="Visit each complete non-overlapping sequence once")
    train_parser.add_argument("--warmup", type=int, default=0)
    train_parser.add_argument("--aligned-chunks", action="store_true",
                              help="Experimental current-chunk conditioning. The default uses the previous latent (PHOTON Eq. 6).")
    train_parser.add_argument("--chunk", type=int, choices=(2, 4), default=4)
    train_parser.add_argument("--steps", type=int, default=100)
    train_parser.add_argument("--batch", type=int, default=4)
    train_parser.add_argument("--length", type=int, default=64)
    train_parser.add_argument("--alpha", type=float, default=0.1)
    train_parser.add_argument("--rate", type=float, default=0.001)
    gen_parser = commands.add_parser("generate")
    gen_parser.add_argument("prompt")
    gen_parser.add_argument("--tokenizer", type=Path, help="Local tokenizer used to prepare the training IDs")
    gen_parser.add_argument("--mode", choices=("hier", "rec"), default="hier")
    gen_parser.add_argument("--tokens", type=int, help="Output budget (32 normally, 64 with --reading-language)")
    gen_parser.add_argument("--parallel-chunks", action="store_true", help="Batch independent token chunks")
    gen_parser.add_argument("--reading-language", choices=("en", "ja", "zh"),
                            help="Use the byte reading checkpoint's one-line answer template")
    gen_parser.add_argument("--compile-greedy", action="store_true", help="Compile the frozen chunk decoder for parallel greedy generation")
    gen_parser.add_argument("--temperature", type=float, default=0)
    for command in (train_parser, gen_parser):
        command.add_argument("--checkpoint", type=Path, required=True)
        command.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.command == "train" and args.size != "tiny" and not args.ids:
        parser.error("Supply pre-tokenized data and --ids for a 32,000-token configuration")
    if args.command == "read-number":
        from numeric_evidence import read_number
        try:
            with args.document.open(encoding="utf8", newline="") as source:
                result = read_number(source.read(), args.question, args.unit)
        except (OSError, UnicodeError) as exc:
            parser.error(str(exc))
        print(json.dumps(asdict(result) if result else None, ensure_ascii=False))
        parser.exit()
    import mlx.core as mx
    mx.random.seed(args.seed)
    (train if args.command == "train" else generate)(args)
