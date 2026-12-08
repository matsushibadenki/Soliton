"""Learn an abstaining temporal vocabulary from paired original/current questions."""

from collections import Counter, defaultdict
from dataclasses import dataclass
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


# Require both a revision and a reference back to the record. An independent
# assignment with a second number is insufficient evidence of a correction.
REVISION = re.compile(
    r"\b(reassigned|reissued|replaced|revised|updated|changed|renumbered|transferred|restamped|corrected|relabeled|moved)\b"
    r"|振り直|付け直|変更|差し替|改ま|移し|打ち直|訂正|更新|重印|转存|重新|改为|改成|更正|换为|换成",
    re.I,
)
REFERENCE_BACK = re.compile(
    r"\b(it|its|that|same)\b|その|それ|同じ|同一|该|这件|这个|这张|这批|它", re.I
)
OTHER_RECORD = re.compile(
    r"\b(another|other|different|separate|both|either)\b|\bsecond (?:record|item|entry)\b"
    r"|もう一|別の|別件|二つの|どちらの|両方|双方|另一|另一个|另外|不同|两条|两份|哪条记录",
    re.I,
)
SHORT_NUMBER = re.compile(r"哪一?个号|什么号|多少号")


def record_question(prompt, *, guarded=False):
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
    if guarded and (
        not REFERENCE_BACK.search(lines[2][6:])
        or not REVISION.search(lines[2][6:])
        or any(OTHER_RECORD.search(lines[i][6:]) for i in (0, 2, 4))
    ):
        return None
    if any(ch.isdigit() for ch in question):
        return None
    if not re.search(
        r"\b(number|code|digits?|identifier|reference|id|label|key in|enter|type in)\b|番号|何番|数字|識別子|識別番号|コード|标签|号码|編號|编号|几号|标识|识别码|哪串|查询码",
        question,
        re.I,
    ) and not (guarded and SHORT_NUMBER.search(question)):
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


def classify(question, tables, margin, patterns, *, guarded=False):
    lang = (
        "ja"
        if re.search(r"[ぁ-ヿ]", question)
        else "zh"
        if re.search(r"[\u3400-\u9fff]", question)
        else "en"
    )
    if guarded and patterns:
        text = unicodedata.normalize("NFKC", question).casefold()
        matches = [
            (m.start(), m.end(), score)
            for score, pattern in patterns[lang].items()
            for m in pattern.finditer(text)
        ]
        # A substring can reverse the meaning of the full phrase (目前 / 前).
        scores = [
            score
            for a, b, score in matches
            if not any(c <= a and b <= d and (c, d) != (a, b) for c, d, _ in matches)
        ]
        if any(s < 0 for s in scores) and any(s > 0 for s in scores):
            return None
    elif patterns:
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


@dataclass(frozen=True)
class Readback:
    prompt: str
    requested_id: str
    other_id: str
    abstention: str
    hold_stale: bool = False

    def status(self, reply, ended):
        value = reply.strip()
        if not ended:
            return "incomplete"
        if value == self.requested_id:
            return "requested"
        if value == self.other_id:
            return "opposite"
        return "outside" if NUMBER.fullmatch(value) else "nonnumeric"


ABSTENTIONS = (
    "I could not verify the number.",
    "番号を確認できません。",
    "无法确认编号。",
)
ROLES = {
    q: (lang, role) for lang, pair in enumerate(DIRECT) for role, q in enumerate(pair)
}


# Only the affirmative current-ID route was qualified for early abstention.
# Exclude negation conservatively; this guard does not infer its scope.
NEGATION = re.compile(
    r"\b(?:not|no|never|without|except|neither|nor|instead|rather)\b|n['’]t\b"
    r"|ない|なく|なかっ|ぬ|ません|除[くい]|以外|違[うい]|不|没|未|勿|别|而非|并非|並非",
    re.I,
)


def install(model, path, *, checkpoint=None, guarded=False, on_mismatch=None):
    if on_mismatch is not None and (
        not guarded or on_mismatch not in ("retry", "abstain", "hold_stale")
    ):
        raise ValueError("Unknown mismatch policy or unguarded readback")
    spec = json.loads(path.read_text())
    if checkpoint is not None:
        import hashlib

        if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != spec["parent_sha256"]:
            raise ValueError(
                "Temporal readback requires its qualified PHOTON checkpoint"
            )

    patterns = compile_terms(spec["tables"]) if spec.get("anchored") else None

    def resolve(prompt):
        q = record_question(prompt, guarded=guarded)
        if q is None:
            return None
        canonical = classify(
            q, spec["tables"], spec["margin"], patterns, guarded=guarded
        )
        return canonical

    def prepare(prompt):
        canonical = resolve(prompt)
        if canonical is None:
            return prompt
        lines = prompt.split("\n")
        lines[4] = "User: " + canonical
        return "\n".join(lines)

    def readback(prompt):
        canonical = resolve(prompt)
        if canonical is None:
            return None
        lang, role = ROLES[canonical]
        lines = prompt.split("\n")
        hold_stale = (
            on_mismatch == "hold_stale"
            and role == 1
            and not NEGATION.search(lines[4][6:])
        )
        ids = [NUMBER.search(lines[i]).group() for i in (0, 2)]
        lines[4] = "User: " + canonical
        return Readback(
            "\n".join(lines), ids[role], ids[1 - role], ABSTENTIONS[lang], hold_stale
        )

    model.readback_plan = readback if on_mismatch else None
    model.on_mismatch = on_mismatch
    model.prepare_temporal_prompt = prepare
    model.guarded_readback = guarded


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
