"""Learn an abstaining temporal vocabulary from paired original/current questions."""

from collections import Counter, defaultdict
from dataclasses import dataclass
import json
import math
import re
import unicodedata

from record_ack import acknowledges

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


# A repeated request and a choice between two actions can still refer to
# one record. Ignore only these modifiers when checking for competing records.
SINGLE_RECORD_MODIFIER = re.compile(
    r"もう一(?:度|回)|\beither\s+(?=(?:to\s+)?(?:retrieve|locate|open|find|recreate|restore|reconstruct|reproduce)\b)",
    re.I,
)


def record_question(prompt, *, guarded=False, action_choice=False):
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
        or any(OTHER_RECORD.search(lines[i][6:]) for i in (0, 2))
        or OTHER_RECORD.search(
            SINGLE_RECORD_MODIFIER.sub("", question) if action_choice else question
        )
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
    retry_prompt: str | None = None
    guard_short_line: bool = False
    digit_swap: dict[int, int] | None = None
    compact_prompt: str | None = None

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
    r"|ない|なく|なかっ|ぬ|ません|除[くい]|以外|違[うい]|不|没|未|勿|(?<![识区分特])别|而非|并非|並非",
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


# An action must act on the relevant object: restoring a database is not
# recreating an intake document, and merely mentioning a search field is
# not a request to open the record. Never infer an ID from its digits.
PURPOSE = {
    "en": (
        re.compile(
            r"\b(?:reproduce|reconstruct|recreate|replicate|restore|make (?:an? )?(?:exact |faithful )?(?:copy|replica) of)\s+(?:(?:the|this|that|an?|our|exact|paper|signed)\s+)*(?:intake|admission|arrival|receiving|check-in)\s+(?:slip|ticket|form|receipt|sheet|card|entry)\b"
        ),
        re.compile(
            r"\b(?:retrieve|open|pull up|look up|locate|find|search for)\s+(?:(?:the|this|that|its|our|matching|database|catalog|registry|case|electronic)\s+)*(?:record|entry|item|file)\b(?!\s+(?:cabinet|drawer|server|room)\b)"
        ),
    ),
    "ja": (
        re.compile(
            r"(?:受付(?:時|票|伝票|用紙|控え)|受け付けた(?:とき|時)|入庫時|受領時)(?:の(?:伝票|用紙|受付票|票|控え))?(?:を|の)(?:そのまま|元どおりに|忠実に)?(?:再現|復元|復刻|再製|写[すし])"
        ),
        re.compile(
            r"(?:記録|レコード|登録情報|登録内容|台帳の項目|該当項目|これ|この項目)(?:を|の)(?:端末で|画面に|一覧から|台帳で|システムで)?(?:検索|呼び出|開[くきい]|引き当て|探[すし])"
        ),
    ),
    "zh": (
        re.compile(
            r"(?:复原|还原|重建|重现|照录|复刻)(?:当时|那张|这张|一张|一份)?(?:收到|收件|受理|入库|接收|签收|登记|进件)(?:时)?(?:填写的|填的|签发的|签收的)?(?:那张|这张|一张|一份)?(?:单子?|登记表|表|卡|凭条|回执)"
        ),
        re.compile(
            r"(?:调出|查找|查出|检索|打开|定位)(?:这条|该条|这份|对应的|对应|这一条|该|系统中的|库里的|一条|那条)*(?:记录|条目|档案)"
        ),
    ),
}
# For indirect requests the displayed object must be a record/row, and a
# copy must be the destination of the identifier or the object being made.
INDIRECT_PURPOSE = {
    "en": (
        re.compile(
            r"\b(?:on|onto|in|make|prepare) (?:an?|the|this|our) (?:facsimile|duplicate|replica|copy)"
            r" of (?:(?:an?|the|this|that|our|signed|paper) )*(?:check-in|intake|admission|arrival|receiving)"
            r" (?:ticket|slip|form|sheet|card|receipt)\b(?! (?:holder|tray|rack|template)\b)"
        ),
        re.compile(
            r"\b(?:to|will|would|should|could|can) (?:bring up|display|show) (?:the|this|that) (?:(?:matching|corresponding|selected|database) )*"
            r"(?:file|record|entry|row)\b(?! (?:cabinet|server|settings|number|count|label|format)\b)"
        ),
    ),
    "ja": (
        re.compile(
            r"(?:受付票|受領票|(?:受け取り|受領|受付)(?:の際|時)(?:に作った|の)(?:控え|票|伝票))"
            r"の(?:複製|写し|コピー)(?:には?|へ|を作)"
        ),
        re.compile(
            r"(?:対象|該当|対応)(?:の|する)(?:行|項目|レコード)を(?:画面に|一覧に)?表示"
        ),
    ),
    "zh": (
        re.compile(
            r"(?:收货|收件|受理|接收)(?:那天|时)(?:签收|填写)的(?:纸条|单据|表格)(?:照样|按原样|原样)誊"
            r"|(?:在|填在)(?:受理回执|收件单|登记表)的(?:副本|复印件)上"
        ),
        re.compile(
            r"把(?:那一|这一|对应的|匹配的)(?:行|条目|记录)显示出来"
            r"|显示(?:匹配|对应)的(?:行|条目|记录)"
        ),
    ),
}
# These constructions describe what a lookup makes visible. Match the
# selected record AND its destination, so asking about a screen is insufficient.
SCREEN_RESULT = {
    "en": re.compile(
        r"\b(?:so (?:that )?(?:the|this) (?:terminal|system|app|workstation) (?:brings|puts)"
        r"|to (?:bring|put)) (?:the|this|that) (?:(?:matching|corresponding|selected) )?"
        r"(?:record|file|entry|row) (?:onto|on) (?:the |my )?(?:screen|display)\b"
        r"(?! (?:settings|label|template)\b)"
    ),
    "ja": re.compile(
        r"(?:該当|対象|対応)(?:の|する)?(?:行|項目|記録|レコード)を(?:端末の)?(?:画面|一覧)(?:に|へ)"
        r"(?:映す|映し出す|出す|表示する)(?:ため|には|のに|とき|際)"
    ),
    "zh": re.compile(
        r"(?:让|使)(?:列表|清单|终端|屏幕)(?:呈现|展示|显示)(?:相应|匹配|对应)的"
        r"(?:那一?|这一?)?(?:栏|行|条目|记录)(?=[，,。？！?]|时|需要|要|应该|$)"
    ),
}
SCREEN_MENTION = re.compile(
    r"\b(?:memos?|notes?|manuals?|instructions|training|about how)\b"
    r"|メモ|手順書|説明書|研修|便条|说明书|培训|教程",
    re.I,
)
HISTORICAL_LOOKUP = re.compile(
    r"\b(?:backup|snapshot|historical|history|archive|intake|admission|receipt)\b"
    r"|バックアップ|履歴|アーカイブ|受付|控え|备份|历史|档案馆|收件|受理",
    re.I,
)
# A time adjective qualifying the storage location gives no date for
# the requested identifier. Keep independent cues such as "current code".
ARCHIVE_LOCATION = re.compile(
    r"\b(?:historical|archived|old|previous)\s+(?:archive|backup|snapshot|database)\b"
    r"|(?:過去|以前|当時)の(?:アーカイブ|バックアップ|スナップショット)"
    r"|(?:历史|旧版|过去的|以前的)(?:备份|档案库|数据库|快照)",
    re.I,
)


# 前/后 in a desk name or a physical position does not date the ID.
def spatial_filter(terms):
    # A longer time cue can end where a location begins (当前台账).
    protected = sorted(
        (t for t in terms if len(t) > 1 and t.endswith(("前", "后"))),
        key=len,
        reverse=True,
    )
    return re.compile(
        "|".join(
            [*map(re.escape, protected), r"(?P<place>前台|后台|眼前|面前|前方|后方)"]
        )
    )


CONDITIONAL = re.compile(
    r"\b(?:if|whether|maybe|possibly|might|unsure)\b|かもしれ|としたら|仮に|せず|如果|也许|可能",
    re.I,
)


def lookup_clause(text):
    # Keep a lookup separate from an earlier, unrelated description.
    return re.split(r"[.!?。！？;；]", text.rstrip(" .!?。！？;；"))[-1]


def purpose_question(q, *, indirect=False, screen=False, language=None):
    text = unicodedata.normalize("NFKC", q).casefold()
    if UNRESOLVED.search(text) or NEGATION.search(text) or CONDITIONAL.search(text):
        return None
    lang = language or language_of(q)
    # Require the purpose and the ID request in the same sentence. An
    # earlier statement of work is not the purpose of a later generic note.
    text = lookup_clause(text)
    if not LOOKUP.search(text):
        return None
    restore, lookup = PURPOSE[lang]
    original = bool(restore.search(text))
    current = bool(lookup.search(text))
    if indirect:
        copy, display = INDIRECT_PURPOSE[lang]
        original = original or bool(copy.search(text))
        current = current or bool(display.search(text))
    if screen and not SCREEN_MENTION.search(text):
        current = current or bool(SCREEN_RESULT[lang].search(text))
    if original == current or (current and HISTORICAL_LOOKUP.search(text)):
        return None
    return DIRECT[LANGUAGES.index(lang)][int(current)]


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
        scope_policy
        not in (
            "ordinary",
            "clarify",
            "purpose",
            "indirect_purpose",
            "screen_result",
            "padded_id",
            "aligned_readback",
            "record_ack",
        )
        or not on_mismatch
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

    compact = scope_policy in ("aligned_readback", "record_ack")
    padded = compact or scope_policy == "padded_id"
    screen = padded or scope_policy == "screen_result"
    locations = spatial_filter(spec["tables"]["zh"]) if screen else None
    indirect = screen or scope_policy == "indirect_purpose"
    purpose = indirect or scope_policy == "purpose"
    clarify = purpose or scope_policy == "clarify"

    def resolve_question(q):
        time_text = ARCHIVE_LOCATION.sub(" ", q) if indirect else q
        evidence = (
            locations.sub(lambda m: " " if m.lastgroup else m.group(), time_text)
            if locations and language_of(q) == "zh"
            else time_text
        )
        canonical = classify(
            evidence,
            spec["tables"],
            spec["margin"],
            patterns,
            guarded=guarded,
            scoped=bool(scope_policy),
        )
        if canonical is None and time_text != q:
            return None, False
        if canonical is None and purpose and patterns:
            # A conflict between explicit times must not be settled by an action.
            text = unicodedata.normalize("NFKC", evidence).casefold()
            if not any(rx.search(text) for rx in patterns[language_of(q)].values()):
                return purpose_question(q, indirect=indirect, screen=screen), True
        return canonical, False

    def resolve(prompt):
        q = record_question(prompt, guarded=guarded, action_choice=padded)
        return resolve_question(q)[0] if q is not None else None

    def prepare(prompt):
        canonical = resolve(prompt)
        if canonical is None:
            return prompt
        lines = prompt.split("\n")
        lines[4] = "User: " + canonical
        return "\n".join(lines)

    def readback(prompt):
        lines = prompt.split("\n")
        if scope_policy == "record_ack" and acknowledges(
            lines, (CONDITIONAL, NEGATION, OTHER_RECORD, UNRESOLVED)
        ):
            return "OK"
        q = record_question(prompt, guarded=guarded, action_choice=padded)
        canonical = None
        if (
            q is None
            and clarify
            and len(lines) == 8
            and lines[-1] == "Assistant: "
            and lines[6].startswith("User: ")
        ):
            # Restore the two original user reports only after our own question.
            original = "\n".join([*lines[:5], "Assistant: "])
            prior = record_question(original, guarded=True, action_choice=padded)
            if (
                prior is not None
                and lines[5]
                == "Assistant: " + CLARIFICATIONS[LANGUAGES.index(language_of(prior))]
                and resolve_question(prior)[0] is None
            ):
                follow = lines[6][6:].strip()
                role = selection_role(follow)
                if role is not None and LOOKUP.search(prior):
                    q = follow
                    canonical = DIRECT[LANGUAGES.index(language_of(prior))][role]
                    lines = original.split("\n")
        if q is None:
            return None
        by_purpose = False
        if canonical is None:
            canonical, by_purpose = resolve_question(q)
        if canonical is None:
            if clarify and LOOKUP.search(q):
                return CLARIFICATIONS[LANGUAGES.index(language_of(q))]
            return None
        lang, role = ROLES[canonical]
        hold_stale = (
            on_mismatch == "hold_stale" and role == 1 and not NEGATION.search(q)
        )
        ids = [NUMBER.search(lines[i]).group() for i in (0, 2)]
        lines[4] = "User: " + canonical
        # A qualified English current-purpose lookup can focus its single retry
        # on the revision report. Full-history role validation remains in force.
        focused = indirect and by_purpose and lang == 0 and role == 1
        digit_swap = None
        if padded and ids[role].startswith("0"):
            # Both three-character IDs together contain at most six distinct digits.
            # The permutation is independent of their order and is its own inverse.
            alias = next(d for d in "123456789" if all(d not in value for value in ids))
            digit_swap = str.maketrans("0" + alias, alias + "0")
        compact_prompt = None
        if compact and not any(
            pattern.search(lines[i][6:])
            for i in (0, 2)
            for pattern in (NEGATION, CONDITIONAL, UNRESOLVED)
        ):
            # Keep both user reports in chronological order, independently of the
            # requested role. Transcript text and subsequent turns stay intact.
            question = ("What was the old number?", "What is the new number?")[role]
            compact_prompt = (
                f"User: The number was {ids[0]}.\nAssistant: OK\n"
                f"User: It was reissued as {ids[1]}.\nAssistant: OK\nUser: {question}\nAssistant: "
            )
        return Readback(
            "\n".join(lines),
            ids[role],
            ids[1 - role],
            ABSTENTIONS[lang],
            hold_stale and not focused,
            "\n".join(lines[2:]) if focused else None,
            guard_short_line=focused and screen,
            digit_swap=digit_swap,
            compact_prompt=compact_prompt,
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
