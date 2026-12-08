"""Recognize affirmative setup turns in the opt-in single-record readback dialogue."""

import re

# Require a named record, an assertion about its ID and a single three-digit
# value. Use full matches so a question or instruction appended to it survives.
EN_KIND = r"(?:tag|pass|label|badge|card|ticket|slip|permit|seal|gauge|sheet|record|file|entry|docket|receipt)"
EN_NAME = rf"(?:[A-Za-z]+[ -]){{0,4}}{EN_KIND}"
JA_NAME = r"[一-龥ぁ-んァ-ヶーの]{0,18}(?:点検証|検印札|入室札|管理票|貸出票|伝票|カード|証|票|札|計)"
ZH_NAME = r"[\u3400-\u9fff]{0,12}(?:检验卡|验印牌|凭证|卡|牌|证|票|单|表|计)"

REGISTRATION = {
    "en": re.compile(
        rf"(?:the|this|our) (?P<name>{EN_NAME}) "
        r"(?:(?:is|was) (?:filed|registered|catalogued|cataloged|indexed) (?:as|under)|"
        r"(?:bears|carries|has) (?:the |a )?(?:identifier|number|code|reference)) (?P<id>[0-9]{3})\.?",
        re.I,
    ),
    "ja": re.compile(
        rf"(?P<name>{JA_NAME})(?:(?:を|は)(?P<file>[0-9]{{3}})で登録しました|"
        r"には(?P<print>[0-9]{3})と(?:あります|記載しました|記されています)|"
        r"の(?:備品)?番号は(?P<number>[0-9]{3})です)。?"
    ),
    "zh": re.compile(
        rf"(?P<name>{ZH_NAME})(?:(?:按|用|以)(?P<file>[0-9]{{3}})(?:登记|入账|入册)|"
        r"的(?:设备号|编号|号码)是(?P<number>[0-9]{3}))。?"
    ),
}
REVISION = {
    "en": re.compile(
        rf"(?:it|its (?:identifier|number|reference|code)|(?:that|the same) (?P<name>{EN_NAME})) "
        r"was (?:renumbered(?: to)?|(?:reissued|reassigned) as|(?:changed|revised|updated) to|replaced with) (?P<id>[0-9]{3})\.?",
        re.I,
    ),
    "ja": re.compile(
        rf"その(?P<name>{JA_NAME})の番号を(?P<id>[0-9]{{3}})に(?:変更|訂正|更新|付け直)しました。?"
    ),
    "zh": re.compile(
        rf"(?:该|这张|该张)(?P<name>{ZH_NAME})的(?:编号|号码)(?:改为|改成|换成|换为|更正为)(?P<id>[0-9]{{3}})。?"
    ),
}
# These forms can look declarative in the absence of question punctuation.
RESERVATION = re.compile(
    r"\b(?:perhaps|allegedly|suppose|supposed|apparently|whether|unless)\b|たぶん|恐らく|おそらく|仮の|多分|もし|なぜ|どうして|本当に|请|是否|为什么|为何|怎么|好像|或许|据说|假如|疑似",
    re.I,
)


def acknowledges(lines, excluded):
    """Only initial assertions and a following update to the same record qualify."""
    if (
        len(lines) not in (2, 4)
        or lines[-1] != "Assistant: "
        or not lines[0].startswith("User: ")
    ):
        return False
    initial = lines[0][6:].strip()
    for lang, pattern in REGISTRATION.items():
        first = pattern.fullmatch(initial)
        if first:
            break
    if (
        first is None
        or any(rx.search(initial) for rx in excluded)
        or RESERVATION.search(initial)
    ):
        return False
    if re.search(r"\band\b|と|および|及び|ならびに|[与和及、]", first["name"], re.I):
        return False
    if len(lines) == 2:
        return True
    if not lines[1].startswith("Assistant: ") or not lines[2].startswith("User: "):
        return False
    text = lines[2][6:].strip()
    update = REVISION[lang].fullmatch(text)
    if (
        update is None
        or any(rx.search(text) for rx in excluded)
        or RESERVATION.search(text)
    ):
        return False
    name = update["name"]
    if name:
        original = first["name"].casefold()
        suffix = name.casefold()
        if original != suffix and not original.endswith(
            (" " if lang == "en" else "") + suffix
        ):
            return False
    return update["id"] != re.search(r"[0-9]{3}", initial).group()
