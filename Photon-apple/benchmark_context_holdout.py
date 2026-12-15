"""Frozen synthetic pilot for cross-language measurement lookups."""

from benchmark_context_exact import question_case
from context_photon import UNAVAILABLE

LANGUAGES = ("en", "ja", "zh")

# Each family is counted once per language combination. Translations are
# related observations, so reports retain the family as well as the languages.
FAMILIES = (
    ("ceramics", "18", "24", "6028", "1567", "range", (
        ("The clay press releases the mould at {} kPa.",
         "Which identifier describes the cast coming free at {} kPa?",
         "Which identifier describes the cast coming free at 18 kPa or above?"),
        ("成形機は{} kPaで粘土の型を外す。",
         "鋳型の固定が{} kPaで解除される記録の番号を教えてください。",
         "鋳型の固定が18 kPa以上で解除される記録の番号を教えてください。"),
        ("压坯机会在 {} kPa 时松开陶土模具。",
         "铸模在 {} kPa 时脱开，记录编号是多少？",
         "铸模在 18 kPa 或更高时脱开，记录编号是多少？"),
    )),
    ("stage-lighting", "90", "125", "4071", "2376", "same-condition-both-revisions", (
        ("The spotlight fades at {} ms.",
         "Which identifier describes the beam dimming at {} ms?", None),
        ("スポットライトは{} msで暗転する。",
         "光の強さが{} msで弱まる記録の番号を教えてください。", None),
        ("聚光灯在 {} ms 时渐暗。",
         "光束在 {} ms 时变弱，记录编号是多少？", None),
    )),
    ("brewery", "32", "40", "9152", "8074", "opposite-action", (
        ("The brewery hoist lifts the malt sack at {} kg.",
         "Which identifier describes raising the bag of grain at {} kg?",
         "Which identifier describes lowering the bag of grain at 40 kg?"),
        ("醸造所の巻上機は{} kgで麦芽袋を持ち上げる。",
         "穀物の袋が{} kgで引き上げられる記録の番号を教えてください。",
         "穀物の袋が40 kgで下ろされる記録の番号を教えてください。"),
        ("酿造厂的升降机在 {} kg 时提起麦芽袋。",
         "谷物口袋在 {} kg 时升起，记录编号是多少？",
         "谷物口袋在 40 kg 时降下，记录编号是多少？"),
    )),
    ("bookbinding", "60", "75", "0196", "7421", "missing-value", (
        ("The binding clamp opens at {} kPa.",
         "Which identifier describes the book holder coming apart at {} kPa?",
         "Which identifier describes the book holder coming apart at 69 kPa?"),
        ("製本用の締め具は{} kPaで開く。",
         "本を押さえる器具が{} kPaで離れる記録の番号を教えてください。",
         "本を押さえる器具が69 kPaで離れる記録の番号を教えてください。"),
        ("装订夹在 {} kPa 时张开。",
         "固定书页的部件在 {} kPa 时分离，记录编号是多少？",
         "固定书页的部件在 69 kPa 时分离，记录编号是多少？"),
    )),
    ("museum-display", "125", "168", "3517", "9041", "wrong-unit", (
        ("The display case door closes at {} ms.",
         "Which identifier describes the glass cabinet shutting at {} ms?",
         "Which identifier describes the glass cabinet shutting at 125 kg?"),
        ("展示ケースの扉は{} msで閉まる。",
         "ガラスの陳列棚が{} msで閉じる記録の番号を教えてください。",
         "ガラスの陳列棚が125 kgで閉じる記録の番号を教えてください。"),
        ("展示柜的门在 {} ms 时关上。",
         "玻璃陈列柜在 {} ms 时合拢，记录编号是多少？",
         "玻璃陈列柜在 125 kg 时合拢，记录编号是多少？"),
    )),
    ("stormwater", "45", "55", "2629", "6873", "missing-identifier", (
        ("The overflow valve diverts runoff at {} kPa.",
         "Which identifier describes routing the rainwater away at {} kPa?", None),
        ("越流弁は{} kPaで流出水を迂回させる。",
         "雨水を別の経路に流すのが{} kPaの記録の番号を教えてください。", None),
        ("溢流阀在 {} kPa 时将径流引到旁路。",
         "雨水在 {} kPa 时被分流，记录编号是多少？", None),
    )),
)


def holdout():
    for family, first, last, first_id, last_id, control, wording in FAMILIES:
        for q_index, lang in enumerate(LANGUAGES):
            _, question, negative = wording[q_index]
            for s_index, source_lang in enumerate(LANGUAGES):
                statement = wording[s_index][0]
                record = f"{family}-{source_lang}"
                sources = [
                    {"record": record, "revision": 11, "text": statement.format(first) + f"\nRecord ID: {first_id}"},
                    {"record": record, "revision": 36, "text": statement.format(last) + f"\nRecord ID: {last_id}"},
                ]
                # Balance which endpoint is requested and which source arrives first.
                index = (q_index + s_index) % 2
                ordered = sources if s_index % 2 == 0 else sources[::-1]
                value, code = ((first, first_id), (last, last_id))[index]
                case = question_case("paraphrase", lang, record, ordered, question.format(value), code)
                yield case, family, source_lang, sources[index]

                controls = [source.copy() for source in sources]
                if control == "same-condition-both-revisions":
                    controls[1]["text"] = statement.format(first) + f"\nRecord ID: {last_id}"
                    negative = question.format(first)
                elif control == "missing-identifier":
                    controls[index]["text"] = statement.format(value)
                    negative = question.format(value)
                ordered = controls if s_index % 2 == 0 else controls[::-1]
                case = question_case(control, lang, record, ordered, negative, UNAVAILABLE[lang])
                yield case, family, source_lang, None
