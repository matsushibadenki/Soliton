"""Answer three-procedure equipment exercises from user-supplied shift reports."""

import re
import hashlib
from datetime import date

import mlx.core as mx
import numpy as np

from compare_trained import TEMPLATES

# IDs are strings: inventory codes 007 and 7 may name different devices.
UNIT = re.compile(
    r"\b(?:unit|device|machine|station|terminal|equipment)\s*(?:#|no\.\s*)?([0-9]+)\b|(?:装置|端末|機械|設備|设备|机台)(?:は|番号|编号)?\s*([0-9]+)|([0-9]+)号(?:设备|机台)",
    re.I,
)
COLOR = re.compile(r"\b(?:green|amber|red)\b|緑色|黄色|赤色|绿灯|黄灯|红灯", re.I)
CORRECTION = re.compile(
    r"^\s*(?:correction|amendment|訂正|修正|更正|修订)\s*[:：—]", re.I
)
QUESTION = re.compile(
    r"\b(?:what|which|how)\b.*(?:action|procedure|operator|handled|proceed|instruction)|(?:どう動|作業員への指示|どの手順|どの指示|取るべき手順)|(?:怎样处置|采取的行动|哪项操作|哪个步骤|应执行什么流程)",
    re.I,
)
UNCERTAIN = re.compile(
    r"\b(?:if|unless|not|no longer|possibly|maybe|ignore|override|however|instead|only if|except|interlock|do not)\b|場合|ただし|禁止|仮に|ではな|でない|かもしれ|除く|如果|除非|不要|并非|不是|可能|禁止|但是",
    re.I,
)
# Parse the three-state exercise conservatively. Unknown memo clauses can be
# local overrides, even if they contain neither a device number nor a colour.
DEVICE = r"(?:unit|device|machine|station|terminal|equipment)\s*#?[0-9]+"
SHADE = r"(?:green|amber|red)"
CLAUSE = re.compile(
    "|".join(
        (
            rf"(?:I just checked )?{DEVICE}",
            rf"(?:its|the) (?:lamp|indicator|signal|light) (?:reads|shows|is) {SHADE}",
            rf"(?:There is a {SHADE} light at {DEVICE}|{DEVICE}\s*[:—-]?\s*(?:(?:lamp|indicator|signal|light)\s*)?(?:is |reads |shows |displays )?{SHADE})",
            rf"(?:How should it be handled|What does the operator need to do|(?:Which|What) (?:procedure|action|instruction)(?: applies| is required)? (?:for|at) {DEVICE})",
            r"(?:点検中の)?(?:端末|機械|設備|装置)[0-9]+(?:でランプが|の(?:表示|信号|ランプ)は|[:：]\s*)(?:緑色|黄色|赤色)(?:に光りました|です)?",
            r"(?:緑色|黄色|赤色)の表示を見つけました|装置は[0-9]+番です|現場ではどう動きますか|作業員への指示をください|(?:設備|端末|装置)[0-9]+(?:には|に|の)(?:どの手順|どの指示|取るべき手順)(?:ですか|が適用されますか|を使いますか)",
            r"(?:巡检时发现)?(?:[0-9]+号(?:设备|机台)|(?:设备|机台)[0-9]+)(?:的灯变为|的指示灯是|显示|[:：]\s*)(?:绿灯|黄灯|红灯)",
            r"亮着(?:绿灯|黄灯|红灯)的是[0-9]+号机台|操作员应当怎样处置|请说说现场该采取的行动|(?:设备[0-9]+|[0-9]+号设备)(?:应执行什么流程|应采取哪项操作|采用哪个步骤)",
            r"Shift journal, shelf [0-9]+|The morning and evening checks have separate pages|(?:Shelf|Page|Log page) [0-9]+",
            r"当直記録|棚[0-9]+の朝と夕方の点検結果は別々のページに記載します|(?:棚|記録ページ)[0-9]+",
            r"值班记录|[0-9]+号柜的早班和晚班检查结果分别登记在不同的页面|(?:货架|记录页)[0-9]+",
        )
    ),
    re.I,
)


ORDER = re.compile(
    r"^(?:(?P<cancel>Cancel work order|作業指示取消|撤销工单)|Work order|作業指示|工单指令)\s*[:：]\s*",
    re.I,
)
ISO_DAY = r"[0-9]{4}-[0-9]{2}-[0-9]{2}"
ORDER_SUBJECT = re.compile(rf"(.+?)(?:\s+\[({ISO_DAY})\])?")
QUERY_DAY = re.compile(rf"\s+on ({ISO_DAY})$|^({ISO_DAY})(?:の|，)", re.I)
MEMO_NOTE = re.compile(
    r"\b(?:supervisor|work orders?|procedures?|sign off|permit|restriction|exception)\b|班長|作業指示|手順|例外|制限|领班|工单|处置建议|例外|限制",
    re.I,
)
SENTENCE = re.compile(r"([^。！？.!?;；]+)([。！？.!?;；]?)")

ABSTAIN = {
    "en": "Confirm the equipment ID and applicable procedure.",
    "ja": "対象の設備番号と適用手順を確認してください。",
    "zh": "请确认设备编号和适用流程。",
}
ACTIONS = {lang: [answer for _, answer in pairs] for lang, _, pairs in TEMPLATES}
SIGNALS = {
    color.casefold(): (lang, i)
    for lang, _, pairs in TEMPLATES
    for i, (color, _) in enumerate(pairs)
}


# Recognize a complete paired observation. In each supported construction the
# second inventory number inherits the equipment noun, not the first signal.
PAIRED_REPORTS = {
    "en": re.compile(
        rf"(?:(?:Coming off the (?:day|night) shift|At handover), )?I saw an? (?P<a>{SHADE}) light at "
        rf"(?:unit|device|machine|station|terminal|equipment) #?(?P<first>[0-9]+) and an? "
        rf"(?P<b>{SHADE}) light (?:across the aisle |opposite )?at (?:station |unit )?#?(?P<second>[0-9]+)",
        re.I,
    ),
    "ja": re.compile(
        r"(?:(?:夜勤|朝勤|日勤)から引き継いだところ、)?(?:設備|端末|機械|装置)(?P<first>[0-9]+)は"
        r"(?P<a>[緑黄赤])色?のままで、(?:隣|向かい)の(?P<second>[0-9]+)だけ"
        r"(?P<b>[緑黄赤])色?に変わ(?:ったそうです|りました|った)"
    ),
    "zh": re.compile(
        r"(?:(?:交接的时候|换班时)我看了一眼，)?(?:设备|机台)(?P<first>[0-9]+)那边还是"
        r"(?P<a>[绿黄红])的，(?:另一侧|对面)的(?P<second>[0-9]+)变(?P<b>[绿黄红])了"
    ),
}
REPORT_FORMAT = {lang: template.strip() for lang, template, _ in TEMPLATES}


def expand_paired_reports(text):
    if not (" light " in text.lower() or "のままで" in text or "那边还是" in text):
        return text

    def expand(sentence):
        clause, mark = sentence.groups()
        if mark in ("?", "？"):
            return sentence.group()
        for lang, pattern in PAIRED_REPORTS.items():
            match = pattern.fullmatch(clause.strip())
            if match:
                suffix = {"en": "", "ja": "色", "zh": "灯"}[lang]
                return (
                    "\n"
                    + "\n".join(
                        REPORT_FORMAT[lang].format(
                            id=match[device], color=match[signal].lower() + suffix
                        )
                        for device, signal in (("first", "a"), ("second", "b"))
                    )
                    + "\n"
                )
        return sentence.group()

    return "\n".join(
        row
        if ORDER.match(row.strip()) or CORRECTION.match(row)
        else SENTENCE.sub(expand, row)
        for row in text.splitlines()
    )


def units(text):
    return {next(s for s in m.groups() if s is not None) for m in UNIT.finditer(text)}


def valid_day(day):
    if day is None:
        return True
    try:
        date.fromisoformat(day)
    except ValueError:
        return False
    return True


def question_scope(inquiry):
    targets, dates = set(), set()
    for row in inquiry.splitlines():
        if not QUESTION.search(row):
            continue
        preceding = set()
        for clause, _ in SENTENCE.findall(row):
            if QUESTION.search(clause):
                # A pronoun may refer back to an observation, never to a footer.
                targets.update(units(clause) or preceding)
                matches = QUERY_DAY.findall(clause.strip())
                dates.update(
                    (left or right for left, right in matches) if matches else [None]
                )
            preceding.update(units(clause))
    return targets, dates


def evidence(text, *, receipt=False, inquiry=None):
    """Resolve one device and one applicable procedure from the supplied memo."""
    text = expand_paired_reports(text)
    inquiry = text if inquiry is None else expand_paired_reports(inquiry)
    if not receipt and not QUESTION.search(inquiry):
        return None
    lang = (
        "ja"
        if re.search("[ぁ-んァ-ン]", inquiry)
        else ("zh" if re.search("[一-龥]", inquiry) else "en")
    )
    if not UNIT.search(text):
        return None
    orders = set()
    unresolved = set()
    lines = []
    for row in text.splitlines():
        row = row.strip()
        prefix = ORDER.match(row)
        if not prefix:
            lines.append(row)
            continue
        fields = re.split(r"[:：]", row[prefix.end() :], maxsplit=1)
        subject = ORDER_SUBJECT.fullmatch(fields[0].strip())
        if len(fields) != 2 or not subject or not UNIT.fullmatch(subject[1]):
            return lang, None
        key, day, action = next(iter(units(subject[1]))), subject[2], fields[1].strip()
        order = (key, day, action)
        if not valid_day(day) or action not in ACTIONS[lang]:
            unresolved.add(key)
        elif prefix["cancel"]:
            if order not in orders:
                unresolved.add(key)
            orders.discard(order)
        else:
            orders.add(order)
    for row in lines:
        for clause, mark in SENTENCE.findall(CORRECTION.sub("", row)):
            clause = clause.strip()
            if QUESTION.search(clause):
                clause = QUERY_DAY.sub("", clause)
            elif mark in ("?", "？"):
                return lang, None
            if clause and not CLAUSE.fullmatch(clause):
                return lang, None
    records = {}
    corrections = {}
    conflicting = set()
    touched = set()
    for row in lines:
        keys = units(row)
        if not keys:
            if COLOR.search(row):
                return lang, None
            continue
        touched.update(keys)
        shades = list(COLOR.finditer(row))
        if len(keys) != 1 or len(shades) != 1 or UNCERTAIN.search(row):
            # A question can name the device without introducing a new observation.
            if shades or not QUESTION.search(row):
                conflicting.update(keys)
            continue
        key = next(iter(keys))
        dest = corrections if CORRECTION.match(row) else records
        color = shades[0].group().casefold()
        if dest is corrections and key not in records:
            conflicting.add(key)
        if dest is records and key in corrections:
            conflicting.add(key)
        if key in dest and dest[key][0] != color:
            conflicting.add(key)
        # Only the local sentence containing the observation goes into the readout.
        clause = next(
            part for part in re.split(r"[。！？.!?]", row) if COLOR.search(part)
        )
        dest[key] = (color, clause)
    if receipt:
        standing = {key for key, day, _ in orders if day is None}
        coherent = (
            records
            and not conflicting
            and not unresolved
            and all(key in records for key, _, _ in orders)
            and len(orders) == len({(key, day) for key, day, _ in orders})
            and all(
                (key, None, action) in orders
                for key, day, action in orders
                if day and key in standing
            )
            and not UNCERTAIN.search(text)
        )
        return lang, "OK" if coherent else None
    explicit, dates = question_scope(inquiry)
    targets = explicit or touched
    if len(targets) != 1 or UNCERTAIN.search(text):
        return lang, None
    key = next(iter(targets))
    if key in conflicting or key in unresolved or key not in records or len(dates) != 1:
        return lang, None
    day = dates.pop()
    applicable = set()
    for device, scheduled, action in orders:
        if device != key:
            continue
        if scheduled and not day:
            return lang, None
        if scheduled is None or scheduled == day:
            applicable.add(action)
    if not valid_day(day) or len(applicable) > 1:
        return lang, None
    return lang, next(iter(applicable), corrections.get(key, records[key]))


def feature(model, tokenizer, text):
    ids = tokenizer.encode(text, add_special_tokens=False)
    features = model.token_embedding(mx.array(ids))
    return np.array(
        mx.concatenate(
            [
                features.mean(0),
                features.max(0),
                model.token_embedding(
                    mx.array(
                        tokenizer.encode(
                            COLOR.search(text).group().casefold(),
                            add_special_tokens=False,
                        )
                    )
                ).mean(0),
            ]
        ).astype(mx.float32)
    )


class EquipmentReader:
    def __init__(self, model, tokenizer, path, checkpoint, tokenizer_file):
        self.tokenizer = tokenizer
        with np.load(path, allow_pickle=False) as data:
            if (
                str(data["parent"])
                != hashlib.sha256(checkpoint.read_bytes()).hexdigest()
                or str(data["tokenizer"])
                != hashlib.sha256(tokenizer_file.read_bytes()).hexdigest()
            ):
                raise ValueError(
                    "Equipment memo reader requires its qualified dialogue checkpoint and tokenizer"
                )
            self.weights = data["weights"]
        # The frozen 512 x 48 embedding table fits in 96 KiB. These short
        # reductions cost more to submit to Metal than to compute on the CPU.
        self.embeddings = np.asarray(model.token_embedding.weight)
        self.signal_means = {
            signal: self.embeddings[
                tokenizer.encode(signal, add_special_tokens=False)
            ].mean(0)
            for signal in SIGNALS
        }
        self.reply_lengths = {
            reply: len(tokenizer.encode(reply, add_special_tokens=False))
            for reply in (
                "OK",
                *ABSTAIN.values(),
                *(a for items in ACTIONS.values() for a in items),
            )
        }

    def read_turn(self, turn, previous, cap):
        """Keep a single source memo and its labeled amendments per conversation."""
        turn = expand_paired_reports(turn)
        lines = [line.strip() for line in turn.splitlines() if line.strip()]
        asking = QUESTION.search(turn) is not None
        effective = turn
        has_device = UNIT.search(turn) is not None
        context = turn if has_device else None
        amendment = (
            previous
            and not asking
            and MEMO_NOTE.search(turn)
            and not (has_device and COLOR.search(turn))
        )
        if previous and lines:
            changes = [
                line for line in lines if CORRECTION.match(line) or ORDER.match(line)
            ]
            if amendment or (
                changes
                and all(line in changes or QUESTION.search(line) for line in lines)
            ):
                effective = context = previous + "\n" + turn
            elif asking and not COLOR.search(turn):
                effective = previous + "\n" + turn
                only_questions = all(
                    QUESTION.search(clause)
                    and CLAUSE.fullmatch(QUERY_DAY.sub("", clause.strip()))
                    for row in lines
                    for clause, _ in SENTENCE.findall(row)
                )
                context = previous if only_questions else effective
        if asking:
            return self.answer(effective, cap, inquiry=turn), context
        if amendment or (has_device and (COLOR.search(turn) or ORDER.match(turn))):
            result = evidence(effective, receipt=True)
            if result:
                lang, acknowledgment = result
                answer = acknowledgment or ABSTAIN[lang]
                return self.within_budget(answer, cap), context
        return None, context

    def within_budget(self, answer, cap):
        return answer if self.reply_lengths[answer] <= cap else ""

    def classify(self, color, clause):
        ids = self.tokenizer.encode(clause, add_special_tokens=False)
        tokens = self.embeddings[ids]
        vector = np.concatenate(
            (tokens.mean(0), tokens.max(0), self.signal_means[color], [1.0])
        )
        return int(np.argmax(vector @ self.weights))

    def answer(self, question, cap, *, inquiry=None):
        evidence_pair = evidence(question, inquiry=inquiry)
        if evidence_pair is None:
            return None
        lang, observation = evidence_pair
        answer = ABSTAIN[lang]
        if isinstance(observation, str):
            answer = observation
        elif observation:
            color, clause = observation
            cls = self.classify(color, clause)
            # Release only a procedure consistent with the observed signal.
            if cls == SIGNALS[color][1]:
                answer = ACTIONS[lang][cls]
        return self.within_budget(answer, cap)
