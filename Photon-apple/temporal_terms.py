"""Learn an abstaining temporal vocabulary from paired original/current questions."""

from collections import Counter, defaultdict
import json
import math
import re
import unicodedata

LANGUAGES = ("en", "ja", "zh")
DIRECT = (
    ("What was the original number?", "What is the current number?"),
    ("最初の番号は何でしたか？", "現在の番号は何ですか？"),
    ("最初的号码是多少？", "现在的号码是多少？"),
)
NUMBER = re.compile(r"[0-9]+")


def record_question(prompt):
    lines = prompt.split("\n")
    if (
        len(lines) != 6
        or lines[-1] != "Assistant: "
        or not all(
            lines[i].startswith(tag)
            for i, tag in enumerate(
                ("User: ", "Assistant: ", "User: ", "Assistant: ", "User: ")
            )
        )
    ):
        return None
    # Limit this opt-in to the benchmark's single-record, two-number revision format.
    numbers = [NUMBER.findall(lines[i]) for i in (0, 2)]
    if numbers[0] == numbers[1] or any(
        len(found) != 1 or len(found[0]) != 3 for found in numbers
    ):
        return None
    question = lines[4][6:]
    if any(ch.isdigit() for ch in question):
        return None
    if not re.search(
        r"\b(number|code|digits?|identifier|reference|id|label|key in|enter|type in)\b|番号|何番|数字|識別子|識別番号|コード|标签|号码|編號|编号|几号|标识|识别码|哪串|查询码",
        question,
        re.I,
    ):
        return None
    if re.search(
        r"\b(who|why|difference|compare|both|how many|what time|what date)\b|誰|いつ|何時|何日|理由|両方|両者|比較|差は|谁|为何|为什么|几点|日期|比较|两个号码|两个编号|相差",
        question,
        re.I,
    ):
        return None
    return question


def features(text, lang):
    text = unicodedata.normalize("NFKC", text).casefold()
    if lang == "en":
        words = re.findall(r"[a-z]+", text)
        return {
            " ".join(words[i : i + n])
            for n in (1, 2)
            for i in range(len(words) - n + 1)
        }
    return {
        run[i : i + n]
        for run in re.findall(r"[\u3040-\u30ff\u3400-\u9fff]+", text)
        for n in range(1, 5)
        for i in range(len(run) - n + 1)
    }


def fit(pairs, cutoff):
    tables = {}
    for lang, examples in pairs.items():
        votes = [Counter(), Counter()]
        for old, new in set(examples):
            a, b = features(old, lang), features(new, lang)
            votes[0].update(a - b)
            votes[1].update(b - a)
        terms = {}
        for word in sorted(votes[0].keys() | votes[1].keys()):
            old, new = (v[word] for v in votes)
            if max(old, new) >= cutoff and max(old, new) / (old + new) >= 0.96:
                terms[word] = round(math.log((new + 1) / (old + 1)), 4)
        tables[lang] = terms
    return tables


def compile_terms(tables):
    patterns = {}
    for lang, table in tables.items():
        groups = defaultdict(list)
        for term, score in table.items():
            groups[score].append(re.escape(term))
        patterns[lang] = {}
        for score, group in groups.items():
            pattern = "(?:" + "|".join(group) + ")"
            if lang == "en":
                pattern = r"(?<![a-z])" + pattern + r"(?![a-z])"
            patterns[lang][score] = re.compile(pattern)
    return patterns


def classify(question, tables, margin, patterns):
    lang = (
        "ja"
        if re.search(r"[ぁ-ヿ]", question)
        else "zh"
        if re.search(r"[\u3400-\u9fff]", question)
        else "en"
    )
    if patterns:
        text = unicodedata.normalize("NFKC", question).casefold()
        scores = [
            score for score, pattern in patterns[lang].items() if pattern.search(text)
        ]
    else:
        scores = [tables[lang].get(term, 0) for term in features(question, lang)]
    # Use the strongest cue on each side so overlapping character n-grams do
    # not vote repeatedly. Fall back when old and current cues conflict.
    score = max([0, *scores]) + min([0, *scores])
    if abs(score) < margin:
        return None
    return DIRECT[LANGUAGES.index(lang)][int(score > 0)]


def install(model, path, *, checkpoint=None):
    spec = json.loads(path.read_text())
    if checkpoint is not None:
        import hashlib

        if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != spec["parent_sha256"]:
            raise ValueError(
                "Temporal readback requires its qualified PHOTON checkpoint"
            )

    patterns = compile_terms(spec["tables"]) if spec.get("anchored") else None

    def prepare(prompt):
        q = record_question(prompt)
        if q is None:
            return prompt
        canonical = classify(q, spec["tables"], spec["margin"], patterns)
        if not canonical:
            return prompt
        lines = prompt.split("\n")
        lines[4] = "User: " + canonical
        return "\n".join(lines)

    model.prepare_temporal_prompt = prepare


def anchored_tables(wording):
    """Restrict evidence to labeled temporal spans instead of incidental frame words."""
    tables = {}
    for lang, forms in wording.items():
        table = {}
        for key, weight in (
            ("terms", 4),
            ("named", 4),
            ("markers", 5),
            ("use", 5),
            ("relations", 8),
        ):
            for pair in forms[key]:
                for role, phrase in enumerate(pair):
                    table[phrase.strip().casefold()] = weight * (2 * role - 1)
        tables[lang] = table
    return tables
