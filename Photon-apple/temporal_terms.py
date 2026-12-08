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


def language_of(question):
    if re.search(r"[ぁ-ヿ]", question):
        return "ja"
    return "zh" if re.search(r"[\u3400-\u9fff]", question) else "en"


# Bind exclusion only across a short noun phrase. A negation in another
# clause ("without translating, read the current code") cannot change time.
NEGATED_PREFIX = {
    "en": re.compile(
        r"(?:\b(?:not|except|excluding|rather than|instead of|no longer)|n['’]t)\s+(?:(?:the|that|an?|one|already)\s+)*$"
    ),
    "zh": re.compile(
        r"(?:不是|而非|并非|不要|别|不用|不再|没有|非)(?:抄|用|写|填|给我|念|选|选用|已经|已|那个|那一项|原来)*$"
    ),
}
NEGATED_SUFFIX_JA = re.compile(
    r"^(?:された|した|使って|の)?(?:ほう|方|もの|番号|コード)?(?:の)?(?:ではな[いく]|じゃな[いく]|でな[いく]|以外|いない)"
)
UNRESOLVED = re.compile(
    r"\b(?:or|either|not only|not sure|neither)\b|どちら|または|あるいは|かどうか|不确定|还是|或者|不仅|不只是"
)
CLARIFICATIONS = (
    "Do you mean the original number or the current number?",
    "訂正前の番号と現在の番号のどちらですか？",
    "您指的是更正前的编号还是当前的编号？",
)


def classify(question, tables, margin, patterns, *, guarded=False, scoped=False):
    lang = language_of(question)
    if guarded and patterns:
        text = unicodedata.normalize("NFKC", question).casefold()
        matches = [
            (m.start(), m.end(), score)
            for score, pattern in patterns[lang].items()
            for m in pattern.finditer(text)
        ]
        # A substring can reverse the meaning of the full phrase (目前 / 前).
        spans = [
            (a, b, score)
            for a, b, score in matches
            if not any(c <= a and b <= d and (c, d) != (a, b) for c, d, _ in matches)
        ]
        if scoped:
            if UNRESOLVED.search(text):
                return None
            scores = []
            for a, b, score in spans:
                if lang == "ja":
                    excluded = NEGATED_SUFFIX_JA.match(text[b:])
                else:
                    excluded = NEGATED_PREFIX[lang].search(text[:a])
                scores.append(-score if excluded else score)
        else:
            scores = [score for _, _, score in spans]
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


# A missing time is useful to clarify only when the user asks for an ID.
# Questions about its colour, provenance, etc. go through ordinary HierGen.
LOOKUP = re.compile(
    r"\b(?:which|what) (?:\w+ ){0,2}(?:number|code|identifier|digits?)\b|\b(?:read|give|repeat|enter|copy|write|tell|transcribe|put down)\b.*\b(?:number|code|identifier|digits?)\b"
    r"|何番|(?:番号|コード).*(?:読|控え|記入|書|入力|教え|どちら|転記|ですか|お願い)"
    r"|哪一?个号|什么号|多少号|(?:读|念|写|抄|填|给|要|输入).*(?:编号|号码|几号)|(?:编号|号码).*(?:多少|什么|哪个)",
    re.I,
)


def selection_role(reply):
    choice = unicodedata.normalize("NFKC", reply).casefold().strip(" 。.!！")
    for role, options in enumerate(
        (
            (
                "original|old|former|previous",
                "最初|元|当初|以前|訂正前|変更前|旧",
                "最初|原先|旧|更正前",
            ),
            (
                "current|new|latest|updated",
                "現在|現行|最新|訂正後|変更後|新",
                "当前|现在|现行|新|更正后",
            ),
        )
    ):
        en, ja, zh = options
        if re.fullmatch(
            rf"(?:the )?(?:{en})(?: (?:one|number|code))?(?:,? please)?"
            rf"|(?:{ja})(?:の)?(?:ほう|方|番号)?(?:です|でお願いします)?"
            rf"|(?:{zh})(?:的)?(?:那一个|那个|编号|号码)?",
            choice,
        ):
            return role
    return None


def install(
    model, path, *, checkpoint=None, guarded=False, on_mismatch=None, scope_policy=None
):
    if on_mismatch is not None and (
        not guarded or on_mismatch not in ("retry", "abstain", "hold_stale")
    ):
        raise ValueError("Unknown mismatch policy or unguarded readback")
    if scope_policy is not None and (
        scope_policy not in ("ordinary", "clarify") or not on_mismatch
    ):
        raise ValueError("Scoped routing requires a checked readback policy")
    spec = json.loads(path.read_text())
    if checkpoint is not None:
        import hashlib

        if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != spec["parent_sha256"]:
            raise ValueError(
                "Temporal readback requires its qualified PHOTON checkpoint"
            )

    patterns = compile_terms(spec["tables"]) if spec.get("anchored") else None

    def resolve_question(q):
        return classify(
            q,
            spec["tables"],
            spec["margin"],
            patterns,
            guarded=guarded,
            scoped=bool(scope_policy),
        )

    def resolve(prompt):
        q = record_question(prompt, guarded=guarded)
        return resolve_question(q) if q is not None else None

    def prepare(prompt):
        canonical = resolve(prompt)
        if canonical is None:
            return prompt
        lines = prompt.split("\n")
        lines[4] = "User: " + canonical
        return "\n".join(lines)

    def readback(prompt):
        lines = prompt.split("\n")
        q = record_question(prompt, guarded=guarded)
        canonical = None
        if (
            q is None
            and scope_policy == "clarify"
            and len(lines) == 8
            and lines[-1] == "Assistant: "
            and lines[6].startswith("User: ")
        ):
            # Restore the two original user reports only after our own question.
            original = "\n".join([*lines[:5], "Assistant: "])
            prior = record_question(original, guarded=True)
            if (
                prior is not None
                and lines[5]
                == "Assistant: " + CLARIFICATIONS[LANGUAGES.index(language_of(prior))]
                and resolve_question(prior) is None
            ):
                follow = lines[6][6:].strip()
                role = selection_role(follow)
                if role is not None and LOOKUP.search(prior):
                    q = follow
                    canonical = DIRECT[LANGUAGES.index(language_of(prior))][role]
                    lines = original.split("\n")
        if q is None:
            return None
        canonical = canonical or resolve_question(q)
        if canonical is None:
            if scope_policy == "clarify" and LOOKUP.search(q):
                return CLARIFICATIONS[LANGUAGES.index(language_of(q))]
            return None
        lang, role = ROLES[canonical]
        hold_stale = (
            on_mismatch == "hold_stale" and role == 1 and not NEGATION.search(q)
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
