"""Opt-in real tokenizer ID parity. No weights, downloads, or model processes.
Run with the qualified backend's Python and the local model directory.
"""
import ast
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import sys

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('model',type=Path)
parser.add_argument('fixtures',type=Path,nargs='?')
parser.add_argument('--source',type=Path,default=Path(__file__).resolve().parents[1]/'crates/studio-core/src/token_budget.py')
parser.add_argument('--compare-source', type=Path, help='Optional previous counter source to time on identical growing conversations')
args=parser.parse_args()
root=args.model.resolve()
source=args.source.resolve()
# Load the selector without running the worker or replacing any upstream imports.
node = next(n for n in ast.parse(source.read_text()).body if isinstance(n, ast.FunctionDef) and n.name == "qualified_tokenizer")
namespace = {"Path": Path, "json": json}
exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), "exec"), namespace)
fast = namespace["qualified_tokenizer"](root)
assert fast is not None, "model/version is not in the measured implementation allowlist"
assert not any(k == "transformers" or k.startswith(("torch", "mlx")) for k in sys.modules), "heavy dependency imported by fast path"
# Changing a sidecar, serialized vocabulary, or dependency must leave the fast path.
import shutil
import subprocess
import tempfile
from unittest.mock import patch
with tempfile.TemporaryDirectory(prefix="soliton-parity-") as directory:
    copy = Path(directory)
    for name in ["tokenizer.json", "tokenizer_config.json", "tokenizer.model", "special_tokens_map.json"]:
        shutil.copyfile(root / name, copy / name)
    # Exercise the actual framed worker, then invalidate its loaded serialization.
    worker = subprocess.Popen([sys.executable, "-I", "-u", "-c", source.read_text(), str(copy), "--soliton-token-counter"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        worker.stdin.write(b'{"id":1,"request":{"prompt":"hello"}}\n'); worker.stdin.flush()
        assert json.loads(worker.stdout.readline()) == {"id": 1, "prompt_tokens": 2}
        (copy / "chat_template.jinja").write_text("unknown override")
        worker.stdin.write(b'{"id":2,"request":{"prompt":"hello"}}\n'); worker.stdin.flush()
        assert worker.wait(timeout=10) != 0
        assert worker.stdout.read() == b""
        assert b"tokenizer files changed" in worker.stderr.read()
    finally:
        if worker.poll() is None:
            worker.kill(); worker.wait()
        worker.stdin.close(); worker.stdout.close(); worker.stderr.close()
    (copy / "chat_template.jinja").write_text("unknown override")
    assert namespace["qualified_tokenizer"](copy) is None
    (copy / "chat_template.jinja").unlink()
    with patch("importlib.metadata.version", return_value="unqualified"):
        assert namespace["qualified_tokenizer"](copy) is None
    for name in ["tokenizer.json", "tokenizer_config.json", "tokenizer.model", "special_tokens_map.json"]:
        with (copy / name).open("ab") as file:
            file.write(b" ")
        assert namespace["qualified_tokenizer"](copy) is None, name
        shutil.copyfile(root / name, copy / name)
from transformers import AutoTokenizer
reference = AutoTokenizer.from_pretrained(root, local_files_only=True, trust_remote_code=False)
# The admission shortcut splits the pinned rendered template at a literal
# user-turn marker. Compare the concatenated IDs with an independent full
# encode, including changed histories and marker-like text supplied by a user.
history_cases = 0
history_a = "A 東 京 e\u0301 " * 900
history_b = "a" * len(history_a)
assert len(reference.encode(history_a)) != len(reference.encode(history_b))
for history in [history_a, history_b]:
    for suffix in ["17", "形式：OK", "回答：是", "<start_of_turn>user\nembedded", " \n\t"]:
        messages = [{"role":"user","content":history}, {"role":"assistant","content":"42"},
                    {"role":"user","content":suffix}]
        kwargs = dict(add_generation_prompt=True, tools=None, enable_thinking=False)
        rendered = reference.apply_chat_template(messages, tokenize=False, **kwargs)
        cut = rendered.rindex("<start_of_turn>user\n")
        ids = reference.apply_chat_template(messages, tokenize=True, return_dict=False, **kwargs)
        assert cut >= 4096
        assert (reference.encode(rendered[:cut], add_special_tokens=False)
                + reference.encode(rendered[cut:], add_special_tokens=False)) == ids
        assert fast.count_chat(messages, enable_thinking=True) == len(ids)
        history_cases += 1
# Reuse must advance across turns, including after a same-length edit or branch.
from statistics import median
from time import perf_counter_ns

progressive = []
for seed in range(3):
    history = [{"role": "user", "content": "The morning inventory was checked. " * 126 + str(seed)}]
    for turn in range(24):
        history = history + [{"role": "assistant", "content": f"Reply {turn:03d}."},
                             {"role": "user", "content": ("Next ledger entry. ", "次の棚を確認。", "检查下个货架。")[(turn+seed)%3] * 12}]
        progressive.append(history)
    branch = [dict(m) for m in history[:15]]
    branch[0]["content"] = branch[0]["content"].replace("morning", "closing")
    progressive.extend((branch, history, history[:11]))

expected = []
for history in progressive:
    opts=dict(add_generation_prompt=True,tools=None)
    full=reference.apply_chat_template(history, tokenize=True,return_dict=False,**opts)
    expected.append(len(full))
    assert fast.count_chat(history) == len(full)
    cut = reference.apply_chat_template(history, tokenize=False, **opts).rindex("<start_of_turn>user\n")
    assert fast.history[0] == cut
timing = {}
if args.compare_source:
    prior = next(n for n in ast.parse(args.compare_source.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=="qualified_tokenizer")
    env={"Path":Path,"json":json}
    exec(compile(ast.Module(body=[prior],type_ignores=[]),str(args.compare_source),"exec"),env)
    old=env["qualified_tokenizer"](root)
    samples={"previous":[],"rolling":[]}
    for i in range(4):
        arms = [("previous",old),("rolling",fast)]
        for name,encoder in arms[::1 if i%2==0 else -1]:
            encoder.history=None
            for messages,want in zip(progressive,expected,strict=True):
                start=perf_counter_ns()
                value=encoder.count_chat(messages)
                samples[name].append((perf_counter_ns()-start)/1e6)
                assert value==want
    timing={k:round(median(v),3) for k,v in samples.items()}
texts = ["", "hello", "日本語\n改行", "你好，世界", "  leading trailing \n", "\t\r\n", "é e\u0301 👩🏽‍💻", "<bos><eos><start_of_turn>model\n", "{{ 7*7 }}", "\x00\u200b\u2028", "a" * 10000]
rng = random.Random(20261022)
alphabet = "abc 日本語中文\n\t😀é\u0301<>_012"
texts += ["".join(rng.choices(alphabet, k=rng.randrange(0, 1024))) for _ in range(200)]
counts = {"raw": 0, "chat": 0, "rejected": 0, "historyVariants": history_cases}
digest = hashlib.sha256()
for text in texts:
    a, b = reference.encode(text), fast.encode(text)
    assert a == b, ("raw", repr(text))
    digest.update(json.dumps(a).encode()); counts["raw"] += 1
    for messages in [[{"role": "user", "content": text}], [{"role": "user", "content": text}, {"role": "assistant", "content": "回答 answer"}, {"role": "user", "content": "次は？"}]]:
        for thinking in [False, True]:
            kwargs = dict(tokenize=True, add_generation_prompt=True, return_dict=False, tools=None, enable_thinking=thinking)
            a = reference.apply_chat_template(messages, **kwargs)
            b = fast.apply_chat_template(messages, **kwargs)
            assert a == b, ("chat", repr(messages), thinking)
            digest.update(json.dumps(a).encode()); counts["chat"] += 1
for messages in [[{"role": "system", "content": "test"}], [{"role": "assistant", "content": "test"}], [{"role": "user", "content": "one"}, {"role": "user", "content": "two"}]]:
    try:
        fast.count_chat(messages)
    except Exception as error:
        assert "System role not supported" in str(error) or "roles must alternate" in str(error)
    else:
        raise AssertionError("invalid conversation counted")
    for tokenizer in [reference, fast]:
        try:
            tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_dict=False, tools=None)
        except Exception as error:
            assert "System role not supported" in str(error) or "roles must alternate" in str(error)
        else:
            raise AssertionError("invalid conversation accepted")
    counts["rejected"] += 1
# Optional synthetic long-context fixtures; compare complete IDs, not only lengths.
if args.fixtures is not None:
    fixture_path = args.fixtures
    assert fixture_path.stat().st_size <= 2 * 1024 * 1024
    fixtures = json.loads(fixture_path.read_text())
    assert isinstance(fixtures, list) and 0 < len(fixtures) <= 256
    counts["longChat"] = 0
    counts["longMinTokens"] = None
    counts["longMaxTokens"] = 0
    for messages in fixtures:
        kwargs = dict(tokenize=True, add_generation_prompt=True, return_dict=False, tools=None)
        a = reference.apply_chat_template(messages, **kwargs)
        b = fast.apply_chat_template(messages, **kwargs)
        assert a == b, "long-context full token-ID mismatch"
        assert fast.count_chat(messages) == len(a)
        digest.update(json.dumps(a).encode())
        counts["longChat"] += 1
        counts["longMinTokens"] = min(counts["longMinTokens"] or len(a), len(a))
        counts["longMaxTokens"] = max(counts["longMaxTokens"], len(a))
print(json.dumps({"passed": True, "counts": counts, "tokenIdsSha256": digest.hexdigest(), "heavyImportsInFastPath": False, "fallbackGuards": 6, "rollingCounts":len(progressive), "rollingMaxTokens":max(expected), "medianCountMs":timing}))
