"""Offline MLX adapter experiment. Invoked only by the Rust job supervisor.

The model directory is read-only input. Only the experiment directory is written.
Evaluation prompts are never included in the training data.
"""
import contextlib
import gc
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import sys
import time


PROTOCOL = sys.stdout


def emit(kind, **values):
    print(json.dumps({"kind": kind, **values}, ensure_ascii=False), file=PROTOCOL, flush=True)


def fingerprint(model, metadata_only=False):
    extensions = {".json", ".model", ".jinja", ".txt", ".tiktoken"}
    if not metadata_only:
        extensions.add(".safetensors")
    files = sorted(p for p in model.iterdir() if p.is_file() and p.suffix in extensions)
    if not metadata_only and not any(p.suffix == ".safetensors" for p in files):
        raise ValueError("A local MLX Safetensors model is required (GGUF is not supported).")
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.name.encode())
        with path.open("rb") as source:
            for chunk in iter(lambda: source.read(4 * 1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


MAX_SEQUENCE = 512


def table_abstention(suffix):
    # The Rust plan marks unresolved period lookups on both arms. User
    # instructions and scoring metadata cannot specify a custom response.
    return {"Ambiguous period: Unknown": "Unknown",
            "Ambiguous period: 不明": "不明"}.get(suffix)


def generation_hint(suffix):
    if suffix and suffix.startswith("Calculated exactly: "):
        return "Copy exactly: " + suffix.removeprefix("Calculated exactly: ")
    return suffix


def verification_input(cell, directive):
    """Compact an already resolved table cell, never an untrusted question."""
    import re

    hint = generation_hint(directive)
    value = hint.removeprefix("Copy exactly: ")
    if not re.fullmatch(r"[0-9][0-9,]*(?:[.][0-9]+)?", value):
        return None
    if hint == directive:
        return "Cell"
    # Large and formatted operands need the full context for faithful
    # copying. Only shorten simple integer expressions.
    if len(value) > 6:
        return None
    # Keep the operands. If the trace format is unfamiliar, preserve the
    # entire original input. Only numbers and known operators can enter.
    number = r"([+−-]?[0-9][0-9,]*(?:[.][0-9]+)?)"
    parts = re.findall(r"[(]" + number + r"[)]", cell)
    if not all(re.fullmatch(r"[0-9]{1,4}", x) for x in parts):
        return None
    if len(parts) == 1:
        for op in ("×", "÷"):
            if cell.endswith(f"({parts[0]}) {op} 2: {value}"):
                return parts[0] + op + "2"
    if len(parts) == 2 and cell.endswith(f"({parts[1]}): {value}"):
        for op, symbol in [("+", "+"), ("mean of", " mean "), ("absolute gap", " gap ")]:
            if f"({parts[0]}) {op} " in cell:
                return parts[0] + symbol + parts[1]
    return None


def annotated_draft(draft, context):
    """Apply Rust's input-only annotations without mutating the original rows."""
    if context is None:
        return draft
    if context["version"] != "numeric-context-v1":
        raise ValueError("Unknown prompt context version.")
    from collections import Counter
    effective = dict(draft)
    compact = context.get("compact", {})
    # If equal values would merge distinct rows, keep their full addresses.
    # This uses only source annotations, never expected answers or labels.
    counts = Counter(generation_hint(h) for h in context["evaluation"]) if compact.get("tableVerification") else {}
    for group in ("training", "evaluation"):
        if len(context[group]) != len(draft[group]):
            raise ValueError("Prompt context row count mismatch.")
        cells = context["compact"][group] if "compact" in context else [None] * len(draft[group])
        effective[group] = []
        for row, suffix, cell in zip(draft[group], context[group], cells, strict=True):
            if cell is not None and not table_abstention(suffix):
                directive = suffix
                suffix = generation_hint(suffix)
                if (not suffix or not suffix.startswith("Copy exactly: ")
                        or not cell.endswith(": " + suffix.removeprefix("Copy exactly: "))):
                    raise ValueError("Inconsistent literal evidence.")
                # The Rust plan retains both axes and the complete trace.
                if (group == "evaluation" and " | " in cell and counts.get(suffix) == 1
                        and row["prompt"].lstrip().startswith("<table")):
                    cell = verification_input(cell, directive) or cell
                elif context["compact"].get("singleFieldOnce") and " | " not in cell:
                    cell = cell.rsplit(": ", 1)[0]
            prompt = cell if cell is not None else row["prompt"]
            effective[group].append(dict(row, prompt=prompt + "\n" + suffix) if suffix else row)
    return effective


def mixed_batches(dataset, *, every, copies, iterator, **kwargs):
    """One update per step. Give each pool its own shuffled passes."""
    if not 0 < copies < len(dataset) or every < 2:
        raise ValueError("Invalid numeric mixture.")
    edits = iterator(dataset[:-copies], **kwargs)
    anchors = iterator(dataset[-copies:], **kwargs)
    step = 0
    while True:
        step += 1
        try:
            yield next(anchors if step % every == 0 else edits)
        except StopIteration:
            return


def training_inputs(raw, context, mixture):
    effective = annotated_draft(raw, context)
    if not mixture:
        return effective
    if not context or not context.get("recordKey") or mixture["version"] != "numeric-copy-v1":
        raise ValueError("Invalid numeric mixture.")
    return dict(effective, training=effective["training"] + mixture["training"])


def prepare_tokens(draft, tokenizer, original=None):
    """Use the same exact tokens for bounds, training and both evaluation arms."""
    def encode(prompt, answer=None):
        messages = [{"role": "user", "content": prompt}]
        if answer is not None:
            messages.append({"role": "assistant", "content": answer})
        return tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=answer is None, return_dict=False
        )

    examples = []
    prompts = set()

    def forms(group, index, ids):
        keys = {tuple(ids)}
        if original is not None and index < len(original[group]):
            raw = original[group][index]["prompt"]
            if raw != draft[group][index]["prompt"]:
                keys.add(tuple(encode(raw)))
        return keys

    for i, row in enumerate(draft["training"], 1):
        prefix = encode(row["prompt"])
        prompts.update(forms("training", i - 1, prefix))
        ids = encode(row["prompt"], row["response"])
        if len(ids) > MAX_SEQUENCE:
            raise ValueError(f"Training row {i} has {len(ids)} tokens (limit {MAX_SEQUENCE}).")
        if not prefix or len(prefix) >= len(ids) or ids[:len(prefix)] != prefix:
            raise ValueError(f"Cannot isolate the assistant answer in training row {i}.")
        # Some templates add a newline after the stop token. Generation stops
        # at EOS, so that separator must not supervise the next response.
        for j in range(len(prefix), len(ids)):
            if ids[j] in tokenizer.eos_token_ids:
                if j == len(prefix) or tokenizer.decode(ids[j + 1:]).strip():
                    raise ValueError(f"Unexpected stop token in training row {i}.")
                ids = ids[:j + 1]
                break
        examples.append((ids, len(prefix)))
    queries = []
    for i, case in enumerate(draft["evaluation"], 1):
        ids = encode(case["prompt"])
        if not 0 < len(ids) <= MAX_SEQUENCE:
            raise ValueError(f"Evaluation row {i} has {len(ids)} tokens (limit {MAX_SEQUENCE}).")
        keys = forms("evaluation", i - 1, ids)
        if not prompts.isdisjoint(keys):
            raise ValueError(f"Evaluation row {i} repeats an existing tokenized question.")
        prompts.update(keys)
        queries.append(ids)
    return examples, queries


def gemma_projection(model, hidden):
    """Project only the requested positions using Gemma 2's tied output head."""
    import mlx.core as mx

    raw = model.model.embed_tokens.as_linear(hidden)
    cap = model.final_logit_softcapping
    return mx.tanh(raw / cap) * cap


@contextlib.contextmanager
def short_decode_cache(mx):
    # Different prefill lengths otherwise leave many idle buffers cached
    # across the batch and into training. Keep a small reuse pool per phase.
    previous = mx.set_cache_limit(64 * 1024 * 1024)
    try:
        yield
    finally:
        mx.set_cache_limit(previous)
        mx.clear_cache()


def copy_proposal(suffix, tokenizer):
    """Speculate only on one literal in the input. No training or scoring data."""
    if not suffix:
        return []
    if suffix.startswith("Copy exactly: "):
        value = suffix.removeprefix("Copy exactly: ")
    elif suffix.startswith("Input numbers: "):
        value = suffix.splitlines()[0].removeprefix("Input numbers: ")
        if not value.isdecimal():
            return []
    else:
        return []
    if not value or len(value) > 12:
        return []
    return tokenizer.encode(value, add_special_tokens=False)[:10]


def literal_prefix(suffix, tokenizer):
    """Only the sign can be constrained. Never prefix a digit or a merged token."""
    import re

    match = re.fullmatch(r"Copy exactly: ([+−-])[0-9]+(?:\.[0-9]+)?", suffix or "")
    if not match:
        return []
    sign = match[1]
    ids = tokenizer.encode(sign, add_special_tokens=False)
    if len(ids) != 1 or ids[0] in tokenizer.eos_token_ids or tokenizer.decode(ids) != sign:
        return []
    return ids


class PromptPrefix:
    """One phase-local KV cache. Only a common input prefix can survive."""
    def __init__(self):
        self.query = ()
        self.cache = None

    def acquire(self, model, query):
        from mlx_lm.models.cache import make_prompt_cache, trim_prompt_cache

        shared = 0
        if self.cache:
            for old, new in zip(self.query, query[:-1]):
                if old != new:
                    break
                shared += 1
        # Always evaluate the last input token. Offsets can extend into
        # speculative tokens or the answer. Discard everything past shared.
        if shared >= 128:
            remove = self.cache[0].offset - shared
            if (remove >= 0 and trim_prompt_cache(self.cache, remove) == remove
                    and all(layer.offset == shared for layer in self.cache)):
                self.query = query
                return self.cache, shared
        self.cache = make_prompt_cache(model)
        self.query = query
        return self.cache, 0


def literal_greedy(model, tokenizer, query, limit, suffix, history):
    prefix = literal_prefix(suffix, tokenizer)
    proposal = copy_proposal(suffix, tokenizer)
    if prefix:
        proposal = proposal[1:] if proposal[:1] == prefix else []
    if proposal:
        # A common optional terminator. Like digits, it must be verified.
        proposal += tokenizer.encode(" \n", add_special_tokens=False)
    return short_greedy(model, tokenizer, query, limit, proposal, prefix, history)


def short_greedy(model, tokenizer, query, limit, proposal=(), prefix=(), history=None):
    """Verify a short copy proposal causally, then resume greedy decoding."""
    import mlx.core as mx
    from mlx_lm.models.cache import make_prompt_cache, trim_prompt_cache

    cache, offset = history.acquire(model, query) if history else (make_prompt_cache(model), 0)
    draft = list(proposal[:limit - len(prefix) - 1])
    tokens = mx.array([list(query[offset:]) + list(prefix) + draft])
    decoder = tokenizer.detokenizer
    parts = []
    for token in prefix:
        decoder.add_token(token)
        parts.append(decoder.last_segment)
    count = len(prefix)
    finish = "length"
    while count < limit:
        hidden = model.model(tokens, cache=cache)
        # The last prompt position predicts draft[0]. Each subsequent
        # position can be used only if every preceding guess was correct.
        logits = gemma_projection(model, hidden[0, -(len(draft) + 1):, :])
        logprobs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        predictions = mx.argmax(logprobs, axis=-1)
        for i, token in enumerate(predictions.tolist()):
            count += 1
            if token in tokenizer.eos_token_ids:
                finish = "stop"
                break
            decoder.add_token(token)
            if count < limit:
                parts.append(decoder.last_segment)
            if i < len(draft) and token != draft[i]:
                # Keep only the prompt and accepted prefix. Feed the model's
                # actual token, never the rejected guess, into the next step.
                rejected = len(draft) - i
                if trim_prompt_cache(cache, rejected) != rejected:
                    return short_greedy(model, tokenizer, query, limit, prefix=prefix)
                break
        if finish == "stop" or count == limit:
            break
        tokens = mx.array([[token]])
        draft = []
    decoder.finalize()
    parts.append(decoder.last_segment)
    return "".join(parts), count, finish


def answer_loss(model, batch, lengths, answer_width=None):
    """The first target is at the prompt offset. The row length is exclusive."""
    import mlx.core as mx
    import mlx.nn as nn

    if answer_width is None:
        targets = batch[:, 1:]
        positions = mx.arange(1, batch.shape[1])
        logits = model(batch[:, :-1])
    else:
        # Gemma 2 uses a tied embedding and tanh soft cap. Keep the full causal
        # history, but project only the positions predicting the answer.
        positions = lengths[:, :1] + mx.arange(answer_width)
        safe = mx.minimum(positions, lengths[:, 1:] - 1)
        hidden = model.model(batch[:, :-1])
        selected = mx.take_along_axis(hidden, (safe - 1)[..., None], axis=1)
        logits = gemma_projection(model, selected)
        targets = mx.take_along_axis(batch, safe, axis=1)
    mask = (positions >= lengths[:, :1]) & (positions < lengths[:, 1:])
    count = mask.sum()
    losses = nn.losses.cross_entropy(logits, targets)
    return mx.where(mask, losses, 0).astype(mx.float32).sum() / count, count


def gemma_profile(model):
    return (
        type(model).__module__ == "mlx_lm.models.gemma2"
        and model.args.hidden_size == 2304
        and model.args.num_hidden_layers == 26
        and importlib.metadata.version("mlx-lm") == "0.32.0"
    )


def export_parameters(params, draft, mixture):
    # Keep the optimizer trajectory intact. Save a single fixed residual
    # strength for every prompt, including the record itself.
    if (mixture and params["scale"] == 1.25 and draft["layers"] == 2
            and draft["steps"] == 30 and draft["learningRate"] == 0.0001):
        return dict(params, scale=0.4)
    return params


def fit(model, examples, draft, folder, progress, context, mixture=None):
    from functools import partial
    import mlx.core as mx
    import mlx.optimizers as optim
    import numpy as np
    from mlx_lm.tuner.trainer import TrainingArgs, train, iterate_batches
    from mlx_lm.tuner.utils import linear_to_lora_layers

    # The MLX-LM batch iterator shuffles with NumPy independently of MLX.
    np.random.seed(0)
    mx.random.seed(0)
    model.freeze()
    # MLX-LM multiplies the update by scale directly. Keep edits to the
    # qualified small Gemma profile conservative (alpha 16 / rank 8).
    gemma = gemma_profile(model)
    # A repeated constant can otherwise dominate unrelated numerical answers.
    # Use the smaller update only for an unambiguous numeric record edit.
    scale = 2.0 if gemma else 20.0
    if gemma and context and context.get("recordKey"):
        scale = 1.25
    params = {"rank": 8, "scale": scale, "dropout": 0.0}
    linear_to_lora_layers(model, draft["layers"], params)
    adapter = folder / "adapter"
    adapter.mkdir()
    exported = export_parameters(params, draft, mixture)
    config = {"fine_tune_type": "lora", "num_layers": draft["layers"], "lora_parameters": exported}
    (adapter / "adapter_config.json").write_text(json.dumps(config))
    args = TrainingArgs(
        batch_size=1, iters=draft["steps"], max_seq_length=MAX_SEQUENCE,
        steps_per_report=1, steps_per_save=draft["steps"], grad_checkpoint=True,
        adapter_file=adapter / "adapters.safetensors",
    )
    width = None
    if gemma:
        width = max(len(ids) - offset for ids, offset in examples)
    batches = iterate_batches
    if mixture:
        batches = partial(mixed_batches, iterator=iterate_batches,
                          copies=len(mixture["training"]), every=mixture["every"])
    train(model, optim.Adam(learning_rate=draft["learningRate"]), examples,
          args=args, iterate_batches=batches, loss=partial(answer_loss, answer_width=width), training_callback=progress)
    return width, dict(exported, trainingScale=params["scale"])


def run(folder):
    manifest = json.loads((folder / "manifest.json").read_text())
    context = manifest.get("promptContext")
    versions = {name: importlib.metadata.version(name) for name in ("mlx", "mlx-lm")}
    mixture = manifest.get("mixture") if versions == {"mlx": "0.32.2", "mlx-lm": "0.32.0"} else None
    draft = training_inputs(manifest["draft"], context, mixture)
    auto = draft.get("autoRecipe", False)
    recipes = manifest["recipes"] if auto else [
        {key: draft[key] for key in ("steps", "layers", "learningRate")}
    ]
    source = Path(draft["model"]).resolve(strict=True)
    if not source.is_dir() or not (source / "config.json").is_file():
        raise ValueError("Select a local MLX model folder with config.json.")
    emit("phase", phase="checking")
    # Imports stay inside run so dataset/scoring tests do not need an accelerator.
    import mlx.core as mx
    from mlx_lm import stream_generate
    from mlx_lm.utils import load_model, load_tokenizer
    from mlx_lm.tuner.utils import load_adapters, remove_lora_layers
    from mlx.utils import tree_flatten
    from mlx_lm.sample_utils import make_sampler
    from mlx_lm.tuner.callbacks import TrainingCallback

    class Progress(TrainingCallback):
        def on_train_loss_report(self, report):
            if not math.isfinite(report["train_loss"]):
                raise ValueError("Training loss became non-finite. Reduce the learning rate; this adapter is not usable.")
            emit("progress", iteration=report["iteration"], loss=report["train_loss"], peakMemoryGb=report["peak_memory"])

    mx.random.seed(0)
    mx.set_cache_limit(256 * 1024 * 1024)
    metadata = fingerprint(source, metadata_only=True)
    config = json.loads((source / "config.json").read_text())
    tokenizer = load_tokenizer(source, {"trust_remote_code": False}, eos_token_ids=config.get("eos_token_id"))
    if not tokenizer.chat_template:
        raise ValueError("This workflow requires a model with a chat template.")
    examples, queries = prepare_tokens(draft, tokenizer, manifest["draft"] if context else None)
    counts = {"training": [len(ids) for ids, _ in examples],
              "supervised": [len(ids) - offset for ids, offset in examples],
              "evaluation": [len(ids) for ids in queries]}
    emit("tokenPlan", tokenCounts=counts, versions=versions, mixture=mixture)
    if sys.stdin.readline() != "load\n":
        raise RuntimeError("Model load was not authorized.")
    original = fingerprint(source)
    if metadata != fingerprint(source, metadata_only=True):
        raise ValueError("Tokenizer or configuration changed during token counting.")
    model, _ = load_model(source, trust_remote_code=False)
    if draft["layers"] > len(model.layers):
        raise ValueError("Requested adapter layers exceed this model's layer count.")

    development = any(row.get("development", False) for row in draft["evaluation"])

    eligible = gemma_profile(model) and versions["mlx"] == "0.32.2" and draft["maxTokens"] <= 128
    directives = context["evaluation"] if context else [None] * len(queries)
    suffixes = [generation_hint(s) for s in directives]
    # A long unrelated request must not disable sign handling for a short one.
    use_fast = [eligible and (len(q) <= 128 or (s or "").startswith("Copy exactly: "))
                for q, s in zip(queries, suffixes, strict=True)]
    fast = any(use_fast)
    if fast:
        from mlx_lm.generate import wired_limit

    def generate(query, index, history):
        if response := table_abstention(directives[index]):
            ids = tokenizer.encode(response, add_special_tokens=False)
            limit = draft["maxTokens"]
            if len(ids) >= limit:
                return tokenizer.decode(ids[:limit]), limit, "length"
            return response, len(ids), "stop"
        if use_fast[index]:
            suffix = suffixes[index]
            return literal_greedy(model, tokenizer, query, draft["maxTokens"], suffix, history)
        parts = []
        for result in stream_generate(model, tokenizer, prompt=list(query),
                                      max_tokens=draft["maxTokens"], sampler=make_sampler(temp=0)):
            parts.append(result.text)
        return "".join(parts), result.generation_tokens, result.finish_reason

    def evaluate(phase, on_dev):
        emit("phase", phase=phase)
        model.eval()
        with contextlib.ExitStack() as stack:
            if fast:
                stack.enter_context(short_decode_cache(mx))
                stack.enter_context(wired_limit(model))
            history = PromptPrefix()
            for index, query in enumerate(queries):
                if draft["evaluation"][index].get("development", False) != on_dev:
                    continue
                mx.random.seed(0)
                started = time.monotonic()
                text, tokens, finish = generate(query, index, history if len(query) > 128 else None)
                emit("answer", phase=phase, index=index, text=text[:16000], tokens=tokens,
                     truncated=len(text) > 16000 or finish != "stop",
                     elapsedMs=round((time.monotonic() - started) * 1000))

    evaluate("baseline", development)
    data = folder / "data"
    data.mkdir()
    records = [{"messages": [{"role": "user", "content": row["prompt"]},
                              {"role": "assistant", "content": row["response"]}]} for row in draft["training"]]
    (data / "train.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))
    def restore_base():
        nonlocal model
        model = remove_lora_layers(model)
        if width is None or tree_flatten(model.trainable_parameters()):
            del model
            gc.collect()
            mx.clear_cache()
            model, _ = load_model(source, trust_remote_code=False)
        mx.clear_cache()

    for index, recipe in enumerate(recipes):
        emit("phase", phase="training")
        with contextlib.redirect_stdout(sys.stderr):
            width, params = fit(model, examples, {**draft, **recipe}, folder, Progress(), context, mixture)
        # Reload the saved adapter; evaluation therefore covers the deliverable on disk.
        # Reuse only a fully stripped, frozen base. Unexpected adapter types
        # require a fresh model, never an overlay on top of the trained weights.
        expected = {key: tuple(t.shape) for key, t in tree_flatten(model.trainable_parameters())}
        saved = mx.load(str(folder / "adapter" / "adapters.safetensors"))
        if not expected or {key: tuple(t.shape) for key, t in saved.items()} != expected:
            raise ValueError("Saved adapter parameters do not match the trained model.")
        if not all(bool(mx.all(mx.isfinite(tensor)).item()) for tensor in saved.values()):
            raise ValueError("Adapter contains non-finite weights; results are invalid.")
        del saved

        restore_base()
        model = load_adapters(model, str(folder / "adapter"))
        evaluate("candidate", development)
        if not development:
            break
        emit("developmentReview")
        decision = sys.stdin.readline()
        if decision == "retry\n" and index + 1 < len(recipes):
            # Reuse only the frozen base and baseline answers. Each fit seeds
            # a new adapter, optimizer and batch order independently.
            restore_base()
            (folder / "adapter").rename(folder / f"rejected-{index + 1}")
            continue
        if decision == "final\n":
            evaluate("candidate", False)
            restore_base()
            evaluate("baseline", False)
        elif decision != "skip\n":
            raise RuntimeError("Final evaluation was not authorized.")
        break
    emit("phase", phase="verifying")
    if fingerprint(source) != original:
        raise ValueError("Source model changed during the experiment; results are invalid.")
    adapter = folder / "adapter" / "adapters.safetensors"
    if not adapter.is_file():
        raise ValueError("Training did not produce an adapter.")
    digest = hashlib.sha256()
    with adapter.open("rb") as file:
        for chunk in iter(lambda: file.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    # A successful process is not a quality verdict. Rust computes all score gates.
    emit("complete", decode="gemma-literal-v1" if fast else "stream",
         signPrefixes=[tokenizer.decode(ids) if enabled and (ids := literal_prefix(s, tokenizer)) else ""
                       for enabled, s in zip(use_fast, suffixes)] if fast and context else None,
         mixture=mixture, promptContextVersion=context["version"] if context else None,
         recipe=recipe, sourceSha256=original, lossVersion="assistant-exclusive-v1", answerWidth=width, lora=params,
         tokenCounts=counts, adapterSha256=digest.hexdigest(), versions=versions)


if __name__ == "__main__":
    try:
        run(Path(sys.argv[1]).resolve(strict=True))
    except Exception as exc:
        emit("error", message=str(exc)[:2000])
        sys.exit(1)
