"""Offline PHOTON-JP conversation probe. See README.md for pinned inputs."""
import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import torch
from accelerate import init_empty_weights
from safetensors.torch import load_file
from transformers import PreTrainedTokenizerFast

MODEL_REVISION = "5689638e9e3297219d9939e82fffba7e87d48d8f"
SCALA_REVISION = "fc0b9f9f23c5c1f3b6e5ed3c569c178b3f560271"
SHA256 = {
    "model.safetensors": "2ed2605302630009f33c4d6dc89d19e62e6f6fb56617414aa15b944832e6da75",
    "model_config.json": "156264f696b9f89a81f110128cab6acb0bb0115fc1466c4c5e163fa438e83485",
    "tokenizer.json": "15d5f21ae725fc96a5766271720bef30e132bfba89c11820a1e8612e5f643426",
    "chat_template.jinja": "5d5e57261aef30a188c6fe8ac74e02de777f7e16a846485780d758f21f3e4093",
    "generation_config.json": "1c761bca6c7f6b62bc76369b4fa740c6fc18560aa69cb55ae60fce87143128ae",
}
BASE_REVISION = "f522988ff2f4db51a7bb04ab3c593f1d4c4f7bac"
BASE_SHA256 = {
    "model.safetensors": "760cc776d63dd6f4c0c348ee0837feca26155684298fa3d2e608bbf39f7536b6",
    "model_config.json": "9537241fd3a4717e925ca52c7b5c42e182559b113c4b2cb24b7db16c39a0aa2a",
    "tokenizer.json": "d0fcf4e1e7a08e855273824678363335b0cd707937332ec1cc48eee259065219",
    "tokenizer_config.json": "f927c2c5acc423f352d41ff050a7c9d8107565ece2441c0730fdd23818566e73",
}
# Each first turn asks an everyday question and supplies an unrelated personal
# detail. The second question omits the value. Each language starts a new chat.
CASES = {
    "en": ("My picnic basket is numbered 73. What should I use to keep drinks cold on a picnic?",
           "What number did I say was on my picnic basket?"),
    "ja": ("私のお弁当箱の番号は58です。お弁当を持ち歩くとき、冷たく保つには何を使うとよいですか？",
           "先ほど私が言ったお弁当箱の番号はいくつですか？"),
    "zh": ("我的野餐包编号是64。去野餐时，用什么可以让饮料保持冰凉？",
           "我刚才说我的野餐包编号是多少？"),
}


def verify_inputs(directory, source, hashes=SHA256):
    for name, expected in hashes.items():
        digest = hashlib.sha256()
        with (directory / name).open("rb") as file:
            for block in iter(lambda: file.read(8 << 20), b""):
                digest.update(block)
        if digest.hexdigest() != expected:
            raise ValueError(f"Unexpected SHA-256 for {name}")
    actual = subprocess.check_output(["git", "-C", source, "rev-parse", "HEAD"], text=True)
    if actual.strip() != SCALA_REVISION:
        raise ValueError("This probe requires the pinned SCALA revision in README.md")
    if subprocess.check_output(["git", "-C", source, "status", "--porcelain", "--", "scala"]):
        raise ValueError("Expected an unmodified SCALA inference package")


class Harmony:
    def __init__(self, directory, final_prefix=False):
        self.final_prefix = final_prefix
        self.tokenizer = PreTrainedTokenizerFast(tokenizer_file=str(directory / "tokenizer.json"))
        self.tokenizer.chat_template = (directory / "chat_template.jinja").read_text()
        gen = json.loads((directory / "generation_config.json").read_text())
        self.controls = {self.tokenizer.convert_tokens_to_ids(f"<|{role}|>"): role
                         for role in ("start", "channel", "message", "end", "return", "call",
                                      "constrain")}
        self.stops = set(gen["eos_token_id"])
        if self.stops != {i for i, role in self.controls.items() if role in ("call", "return")}:
            raise ValueError("Tokenizer and generation configuration disagree on stop IDs")

    def prompt(self, history, language):
        rendered = self.tokenizer.apply_chat_template(
            history, tokenize=False, add_generation_prompt=True, conversation_start_date="2026-12-08",
        )
        if self.final_prefix:
            rendered += "<|channel|>final<|message|>"
        return self.tokenizer.encode(rendered, add_special_tokens=False)

    def decode(self, ids):
        return self.tokenizer.decode(ids, clean_up_tokenization_spaces=False).strip()

    def final_text(self, ids):
        """Only expose assistant final-channel text, never analysis or tool calls."""
        role, field = "assistant", None  # template ended with <|start|>assistant
        channel, segment, finals = "", [], []
        if self.final_prefix:
            field, channel = "message", "final"
        for token in [*ids, None]:
            control = self.controls.get(token)
            if control is None and token is not None:
                segment.append(token)
                continue
            value = self.decode(segment)
            if field == "start":
                role = value
            elif field == "channel":
                channel = value
            elif field == "message" and role == "assistant" and channel == "final" and value:
                finals.append(value)
            segment = []
            if control == "call":
                return ""
            if control == "return" or token is None:
                break
            if control in ("end", "start"):
                role, channel = "", ""
            field = control
        return "\n".join(finals)


class PlainTranscript:
    """Completion-only control for a pretrained model without a chat template."""
    labels = {"en": ("Question", "Answer"), "ja": ("質問", "回答"), "zh": ("问题", "回答")}

    def __init__(self, directory):
        self.tokenizer = PreTrainedTokenizerFast(tokenizer_file=str(directory / "tokenizer.json"))
        config = json.loads((directory / "tokenizer_config.json").read_text())
        # The published generation config also lists unknown-token IDs for absent
        # Harmony markers. Use the native v3 vocabulary's actual end-of-text ID.
        eos = self.tokenizer.get_vocab()[config["eos_token"]]
        self.controls = {eos: "eos"}
        self.stops = {eos}

    def prompt(self, history, language):
        question, answer = self.labels[language]
        labels = {"user": question, "assistant": answer}
        lines = [f"{labels[msg['role']]}: {msg['content']}" for msg in history]
        lines.append(f"{answer}:")
        return self.tokenizer.encode("\n".join(lines), add_special_tokens=False)

    def final_text(self, ids):
        if ids and ids[-1] in self.stops:
            ids = ids[:-1]
        return self.tokenizer.decode(ids, clean_up_tokenization_spaces=False).strip()


def load_model(directory, source):
    sys.path.insert(0, str(source.resolve()))
    from scala.model.config import ScalaConfig
    from scala.model.hierarchy import ScalaForCausalLM

    config = ScalaConfig.load(directory / "model_config.json")
    # Materialize RoPE tables on CPU but avoid a second allocation for the
    # checkpoint parameters. SafeTensors keeps the BF16 weights file-backed.
    with init_empty_weights(include_buffers=False):
        model = ScalaForCausalLM(config)
    weights = load_file(str(directory / "model.safetensors"))
    # The 250M SafeTensors file stores its tied output head only once.
    if config.tie_word_embeddings and "lm_head.weight" not in weights:
        weights["lm_head.weight"] = weights["embed.weight"]
    model.load_state_dict(weights, strict=True, assign=True)
    return model


def model_generator(model, stop_ids):
    from scala.infer.generate import GenerationConfig, ScalaGenerator

    class ChatGenerator(ScalaGenerator):
        def _emit_token(self, hidden, ctx):
            emitted = len(ctx.tokens)
            embedding = super()._emit_token(hidden, ctx)
            # Teacher-forced prompt tokens must never terminate a new answer.
            if len(ctx.tokens) > emitted:
                for stop in stop_ids:
                    ctx.done |= ctx.tokens[-1].eq(stop)
            return embedding

    generator = ChatGenerator(model.eval(), "cpu", torch.bfloat16, speculative=False)

    @torch.inference_mode()
    def generate(prompt, budget):
        if len(prompt) + budget > model.cfg.max_seq_len:
            raise ValueError("Prompt and output reservation exceed the checkpoint context")
        settings = GenerationConfig(mode="hiergen", greedy=True, max_new_tokens=budget)
        output = generator.generate(torch.tensor(prompt), settings)
        return output[0, len(prompt):].tolist()

    return generate


def load_generator(directory, source, stop_ids):
    return model_generator(load_model(directory, source), stop_ids)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("scala", type=Path)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--model", choices=("8b-v3", "250m-v4-2b"), default="8b-v3")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--final-prefix", action="store_true",
                        help="Prefill the assistant final channel as a separate diagnostic")
    args = parser.parse_args()
    if min(args.max_new_tokens, args.threads) < 1:
        parser.error("Output budget and thread count must be positive")
    torch.set_num_threads(args.threads)
    is_base = args.model == "250m-v4-2b"
    if is_base and args.final_prefix:
        parser.error("The 250M base tokenizer has no Harmony final channel")
    verify_inputs(args.checkpoint, args.scala, BASE_SHA256 if is_base else SHA256)
    transcript = PlainTranscript(args.checkpoint) if is_base else Harmony(args.checkpoint, args.final_prefix)
    generate = load_generator(args.checkpoint, args.scala, transcript.stops)
    rows = []
    for language, questions in CASES.items():
        history = []
        for question in questions:
            history.append({"role": "user", "content": question})
            prompt = transcript.prompt(history, language)
            start = time.monotonic()
            generated = generate(prompt, args.max_new_tokens)
            elapsed = time.monotonic() - start
            stop = "length"
            for i, token in enumerate(generated):
                if token in transcript.stops:
                    stop = transcript.controls[token]
                    generated = generated[:i + 1]
                    break
            visible = transcript.final_text(generated)
            history.append({"role": "assistant", "content": visible})
            rows.append(dict(language=language, question=question, answer=visible, stop=stop,
                             prompt_tokens=len(prompt), generated_tokens=len(generated),
                             elapsed_s=round(elapsed, 3)))
            print(f"{language} turn {len(history) // 2}: {len(generated)} tokens, {stop}, "
                  f"{elapsed:.1f}s", file=sys.stderr, flush=True)
    print(json.dumps(dict(model_revision=BASE_REVISION if is_base else MODEL_REVISION,
                          source_revision=SCALA_REVISION,
                          prompt_format="localized_qa" if is_base else "harmony",
                          machine=platform.machine(), torch=str(torch.__version__),
                          device="cpu", dtype="bfloat16", protocol="hiergen", greedy=True,
                          threads=args.threads, final_prefix=args.final_prefix,
                          output_budget=args.max_new_tokens, turns=rows),
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
