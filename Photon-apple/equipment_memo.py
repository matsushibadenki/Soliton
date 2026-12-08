"""Answer three-procedure equipment exercises from user-supplied shift reports."""

import re
import hashlib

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


ORDER = re.compile(r"^(?:Work order|作業指示|工单指令)\s*[:：]\s*", re.I)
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


def units(text):
    return {next(s for s in m.groups() if s is not None) for m in UNIT.finditer(text)}


def evidence(text, *, receipt=False):
    """Select an observed record, allowing only a labeled correction to supersede it."""
    if not receipt and not QUESTION.search(text):
        return None
    lang = (
        "ja"
        if re.search("[ぁ-んァ-ン]", text)
        else ("zh" if re.search("[一-龥]", text) else "en")
    )
    lines = text.splitlines()
    inquiry = lines[-1]
    explicit = units(inquiry)
    if not any(units(row) for row in lines):
        return None
    orders = {}
    reports = []
    for row in lines:
        prefix = ORDER.match(row.strip())
        if not prefix:
            reports.append(row)
            continue
        fields = re.split(r"[:：]", row.strip()[prefix.end() :], maxsplit=1)
        if len(fields) != 2 or not UNIT.fullmatch(fields[0].strip()):
            return lang, None
        key, action = next(iter(units(fields[0]))), fields[1].strip()
        if action not in ACTIONS[lang] or (key in orders and orders[key] != action):
            return lang, None
        orders[key] = action
    lines = reports
    for row in lines:
        for clause, mark in re.findall(
            r"([^。！？.!?;；]+)([。！？.!?;；]?)", CORRECTION.sub("", row)
        ):
            if mark in ("?", "？") and not QUESTION.search(clause):
                return lang, None
            if clause.strip() and not CLAUSE.fullmatch(clause.strip()):
                return lang, None
    records = {}
    corrections = {}
    conflicting = set()
    touched = set()
    for row in lines:
        keys = units(row)
        if not keys:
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
        coherent = (
            records
            and not conflicting
            and orders.keys() <= records.keys()
            and not UNCERTAIN.search(text)
        )
        return lang, "OK" if coherent else None
    targets = explicit or touched
    if len(targets) != 1 or UNCERTAIN.search(text):
        return lang, None
    key = next(iter(targets))
    if key in conflicting or key not in records:
        return lang, None
    return lang, orders.get(key, corrections.get(key, records[key]))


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
        self.model, self.tokenizer = model, tokenizer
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

    def read_turn(self, turn, previous, cap):
        """Keep a single source memo and its labeled amendments per conversation."""
        lines = [line.strip() for line in turn.splitlines() if line.strip()]
        asking = QUESTION.search(turn) is not None
        effective = turn
        context = turn if units(turn) else None
        if previous and lines:
            changes = [
                line for line in lines if CORRECTION.match(line) or ORDER.match(line)
            ]
            if changes and all(
                line in changes or QUESTION.search(line) for line in lines
            ):
                effective = context = previous + "\n" + turn
            elif asking and len(lines) == 1 and not COLOR.search(turn):
                effective = previous + "\n" + turn
                context = previous
        if asking:
            return self.answer(effective, cap), context
        if units(turn) and (COLOR.search(turn) or ORDER.match(turn)):
            result = evidence(effective, receipt=True)
            if result:
                lang, acknowledgment = result
                answer = acknowledgment or ABSTAIN[lang]
                return self.within_budget(answer, cap), context
        return None, context

    def within_budget(self, answer, cap):
        return (
            answer
            if len(self.tokenizer.encode(answer, add_special_tokens=False)) <= cap
            else ""
        )

    def answer(self, question, cap):
        evidence_pair = evidence(question)
        if evidence_pair is None:
            return None
        lang, observation = evidence_pair
        answer = ABSTAIN[lang]
        if isinstance(observation, str):
            answer = observation
        elif observation:
            color, clause = observation
            vector = feature(self.model, self.tokenizer, clause)
            cls = int(np.argmax(np.append(vector, 1) @ self.weights))
            # Release only a procedure consistent with the observed signal.
            if cls == SIGNALS[color][1]:
                answer = ACTIONS[lang][cls]
        return self.within_budget(answer, cap)
