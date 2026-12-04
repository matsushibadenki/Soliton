"""Compare exact-prefix SSD reuse against independent cold Gemma 2 generations."""

import argparse
from contextlib import closing
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import tempfile

from mlx_ssd_candidate import Gemma2RequestSnapshot, Gemma2SnapshotStore


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--store-executable", type=Path, required=True)
    args = parser.parse_args()
    if version("mlx-lm") != "0.32.2":
        parser.error("Use the Gemma 2 MLX-LM 0.32.2 environment")

    import mlx.core as mx
    from mlx_lm import load
    from mlx_lm.generate import generate_step
    from mlx_lm.models import cache

    model, tokenizer = load(str(args.model.resolve(strict=True)))
    mx.set_cache_limit(512 * 1024**2)
    history = [{"role": "user", "content": "Remember that the assigned code is 42."},
               {"role": "assistant", "content": "OK"}]

    def render(messages):
        return tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_dict=False
        )

    def question(code):
        return {"role": "user", "content":
                f"The updated code is {code}. Reply with only the updated code."}

    first = render(history + [question("17")])
    edited = render(history + [question("83")])
    unrelated = render([{"role": "user", "content":
                         "The handoff number is 65. What is the handoff number? "
                         "Reply with only the two digits."}])
    limit = 8

    def generate(prompt, store=None, expect_hit=False, stop_after_first=False):
        remaining = prompt
        state = None
        progress = None
        if store is not None:
            snapshot = Gemma2RequestSnapshot(store, prompt, limit, lambda: False)
            state, remaining = snapshot.restore_on_ram_miss(None, prompt)
            if (state is not None) != expect_hit or remaining != (prompt[-1:] if expect_hit else prompt):
                raise RuntimeError("Unexpected SSD lookup or remaining prompt")
            def progress(processed, total):
                snapshot.observe_prefill(state, processed, total)

        if state is None:
            state = cache.make_prompt_cache(model)
        output = []
        with closing(generate_step(
            mx.array(remaining), model, max_tokens=limit, prompt_cache=state,
            prefill_step_size=512, prompt_progress_callback=progress,
        )) as stream:
            for token, _ in stream:
                output.append(token)
                if stop_after_first or token in tokenizer.eos_token_ids:
                    break
        return output

    with tempfile.TemporaryDirectory() as root:
        # This ephemeral store never shares identities with a managed worker.
        identity = {name: hashlib.sha256(("branch-test-" + name).encode()).hexdigest()
                    for name in ("model", "tokenizer", "runtime")}
        store = Gemma2SnapshotStore(root, args.store_executable, 256 * 1024**2, identity, cache)
        references = [generate(prompt) for prompt in (first, edited, unrelated)]
        for output, code in zip(references, ("17", "83", "65"), strict=True):
            if tokenizer.decode(output, skip_special_tokens=True).strip() != code:
                raise RuntimeError(f"Cold reference did not answer {code}: {output}")

        def check(label, prompt, reference, *, hit, interrupted=False):
            actual = generate(prompt, store, hit, interrupted)
            if actual != (reference[:1] if interrupted else reference):
                raise RuntimeError(f"{label}: generated tokens differ from cold reference")
            print(json.dumps(dict(case=label, cache="hit" if hit else "miss", output=actual)))

        check("original", first, references[0], hit=False)
        check("rewrite after shared history", edited, references[1], hit=False)
        check("return to original", first, references[0], hit=True)
        check("abandon rewritten turn after one token", edited, references[1], hit=True,
              interrupted=True)
        check("other conversation after interruption", unrelated, references[2], hit=False)
        check("restore rewritten turn", edited, references[1], hit=True)
        # The final prompt token is deliberately outside the persisted prefix.
        changed_tail = first[:-1] + [references[0][0]]
        tail_reference = generate(changed_tail)
        if changed_tail == first or tail_reference == references[0]:
            raise RuntimeError("Fixture must distinguish the two final input tokens")
        check("different final input token", changed_tail, tail_reference, hit=True)


if __name__ == "__main__":
    main()
