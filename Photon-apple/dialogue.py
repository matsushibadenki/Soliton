"""Run successive user turns using the local dialogue-tuned PHOTON checkpoint."""

import argparse
import re
from pathlib import Path

import mlx.core as mx
from transformers import AutoTokenizer

from photon import Session
from run import byte_pieces, load

BASE = Path(__file__).resolve().parent / "checkpoints/paper-subword"
CAP = 40


def prompt_text(history, question):
    return history + "User: " + question + "\nAssistant: "


def generate_line(model, tokenizer, pieces, prompt, cap):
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
    return raw.partition(b"\n")[0].decode(errors="replace"), emitted, b"\n" in raw


def generate_id_retry(model, tokenizer, pieces, prompt, cap):
    """Only override an early newline after one or two digits in a focused retry."""
    ids = tokenizer.encode(prompt, add_special_tokens=False)
    session = Session(model, ids, "hier", parallel_prefill=True)
    raw = bytearray()
    for spent in range(1, cap + 1):
        token = int(mx.argmax(session.logits).item())
        if pieces[token] == b"\n" and 0 < len(raw) < 3 and raw.isdigit():
            digits = [
                i
                for i, piece in enumerate(pieces)
                if len(piece) == 1 and piece.isdigit()
            ]
            token = digits[int(mx.argmax(session.logits[0, mx.array(digits)]).item())]
        raw.extend(pieces[token])
        if b"\n" in raw:
            return raw.partition(b"\n")[0].decode(errors="replace"), spent, True
        if spent < cap:
            session.consume(token)
    return raw.decode(errors="replace"), cap, False


def aligned_readback(model, tokenizer, pieces, plan, cap):
    """Return None if the qualified four-token path cannot run with this input."""
    if cap < 4 or model.config.chunk**2 != 4:
        return None
    text = plan.compact_prompt
    if plan.digit_swap:
        text = text.translate(plan.digit_swap)
    ids = tokenizer.encode(text, add_special_tokens=False)
    if len(ids) != 96:
        return None
    predict = getattr(model, "compiled_readback", None)
    if predict is None:
        predict = model.compiled_readback = mx.compile(model.next_aligned_block)
    tokens = predict(mx.array([ids]))[0].tolist()
    raw = b"".join(pieces[i] for i in tokens)
    first, newline, _ = raw.partition(b"\n")
    reply = first.decode(errors="replace")
    if plan.digit_swap:
        reply = reply.translate(plan.digit_swap)
    status = plan.status(reply, bool(newline))
    if status == "requested":
        return reply, len(tokens)
    remaining = cap - len(tokens)
    if (
        remaining < 4
        or model.on_mismatch == "abstain"
        or (plan.hold_stale and status == "opposite")
    ):
        return plan.abstention, len(tokens)
    # Retry the user's two original reports. Assistant acknowledgments do not
    # establish an ID and can themselves contain an incorrect number.
    reports = plan.prompt.split("\n")
    reports[1] = reports[3] = "Assistant: OK"
    retry = "\n".join(reports)
    if plan.digit_swap:
        retry = retry.translate(plan.digit_swap)
    reply, count, ended = generate_line(model, tokenizer, pieces, retry, remaining)
    if plan.digit_swap:
        reply = reply.translate(plan.digit_swap)
    answer = reply if plan.status(reply, ended) == "requested" else plan.abstention
    return answer, len(tokens) + count


def line(model, tokenizer, pieces, prompt, *, cap=CAP):
    resolve = getattr(model, "readback_plan", None)
    if resolve:
        plan = resolve(prompt)
        if isinstance(plan, str):
            if cap <= 0 and plan == "OK":
                return "", 0
            return plan, 0
        if plan is None:
            reply, count, _ = generate_line(model, tokenizer, pieces, prompt, cap)
            return reply, count
        if plan.compact_prompt is not None:
            result = aligned_readback(model, tokenizer, pieces, plan, cap)
            if result is not None:
                return result
        # Validate the generated identifier against the requested time. Never
        # substitute an identifier from the transcript for the generated reply.
        first_prompt = prompt if cap <= 8 else plan.prompt
        if plan.digit_swap:
            first_prompt = first_prompt.translate(plan.digit_swap)
        retry = model.on_mismatch != "abstain" and first_prompt != prompt and cap > 8
        reply, spent, ended = generate_line(
            model, tokenizer, pieces, first_prompt, min(cap, 8)
        )
        if plan.digit_swap:
            reply = reply.translate(plan.digit_swap)
        status = plan.status(reply, ended)
        if status == "requested":
            return reply, spent
        if retry and not (plan.hold_stale and status == "opposite"):
            generate_retry = (
                generate_id_retry if plan.guard_short_line else generate_line
            )
            reply, count, ended = generate_retry(
                model, tokenizer, pieces, plan.retry_prompt or prompt, cap - spent
            )
            spent += count
            if plan.status(reply, ended) == "requested":
                return reply, spent
        return plan.abstention, spent

    prepare = getattr(model, "prepare_temporal_prompt", None)
    prepared = prepare(prompt) if prepare else prompt
    guarded = getattr(model, "guarded_readback", False) and prepared != prompt
    if guarded and cap > 8:
        # A three-digit identifier and newline fit within two four-ID chunks.
        # Retry the untouched question once within the caller's total budget.
        answer, spent, ended = generate_line(model, tokenizer, pieces, prepared, 8)
        messages = prompt.split("\n")
        numbers = [re.search(r"[0-9]+", messages[i]).group() for i in (0, 2)]
        if ended and answer.strip() in numbers:
            return answer, spent
        reply, count, _ = generate_line(model, tokenizer, pieces, prompt, cap - spent)
        return reply, spent + count
    reply, count, _ = generate_line(
        model, tokenizer, pieces, prompt if guarded else prepared, cap
    )
    return reply, count


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("turn", nargs="+", help="User messages in conversation order")
    ap.add_argument("--checkpoint", type=Path)
    ap.add_argument(
        "--temporal-readback",
        action="store_true",
        help="Interpret before/after lookup questions in a two-message revision record using the qualified indirect HierGen",
    )

    args = ap.parse_args()
    checkpoint = args.checkpoint or BASE / (
        "indirect.safetensors" if args.temporal_readback else "dialogue.safetensors"
    )
    model, uses_ids = load(checkpoint)
    if args.temporal_readback:
        from temporal_terms import install

        try:
            install(
                model,
                BASE / "temporal-terms.json",
                checkpoint=checkpoint,
                guarded=True,
                on_mismatch="hold_stale",
                scope_policy="record_ack",
            )
        except ValueError as error:
            ap.error(str(error))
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
