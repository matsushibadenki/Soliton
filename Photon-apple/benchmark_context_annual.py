"""Frozen annual-rate evidence cases based on public vital-statistics releases."""

from decimal import Decimal

from benchmark_context_exact import question_case, revisions


ABS = "https://www.abs.gov.au/statistics/people/population"
ONS = "https://www.ons.gov.uk/peoplepopulationandcommunity/birthsdeathsandmarriages/deaths/bulletins/deathsregistrationsummarytables/2024"
MHLW = "https://www.mhlw.go.jp/toukei/saikin/hw/jinkou/kakutei24/dl/03_h1.pdf#page=1"
HUNAN = (
    "https://tjj.hunan.gov.cn/hntj/tpxw/202403/t20240322_33260462.html",
    "https://tjj.hunan.gov.cn/hntj/tjgz/mthntj/202504/t20250421_33649403.html",
)
BEIJING = (
    "https://tjj.beijing.gov.cn/tjsj_31433/tjgb_31445/ndgb_31446/202403/t20240321_3595860.html",
    "https://tjj.beijing.gov.cn/tjsj_31433/tjgb_31445/ndgb_31446/202503/t20250319_4038820.html",
)
PUBLISHERS = {
    "abs": "Australian Bureau of Statistics", "ons": "Office for National Statistics",
    "mhlw": "Ministry of Health, Labour and Welfare of Japan",
    "hunan": "Hunan Provincial Bureau of Statistics", "beijing": "Beijing Municipal Bureau of Statistics",
}

# Values are the published 2023 and 2024 column entries, in that order.
# Separate evaluation records are compact transcriptions, including cases
# where the publisher presents both years in the same table or paragraph.
SERIES = {
    "en": (
        ("abs", "birth", "Crude birth rate", "population", 1000, "10.8", "10.7", (ABS + "/births-australia/2024",) * 2),
        ("abs", "death", "Crude death rate", "population", 1000, "6.875", "6.884", (ABS + "/deaths-australia/2024",) * 2),
        ("abs", "standardized", "Standardised death rate", "standard", 1000, "5.130", "5.078", (ABS + "/deaths-australia/2024",) * 2),
        ("abs", "infant", "Infant mortality rate", "births", 1000, "3.17", "3.27", (ABS + "/deaths-australia/2024",) * 2),
        ("ons", "death", "Crude mortality rate", "population", 100000, "951.5", "920.0", (ONS,) * 2),
    ),
    "ja": (
        ("mhlw", "birth", "出生率", "population", 1000, "6.0", "5.7", (MHLW,) * 2),
        ("mhlw", "death", "死亡率", "population", 1000, "13.0", "13.3", (MHLW,) * 2),
        ("mhlw", "natural", "自然増減率", "population", 1000, "-7.0", "-7.6", (MHLW,) * 2),
        ("mhlw", "marriage", "婚姻率", "population", 1000, "3.9", "4.0", (MHLW,) * 2),
        ("mhlw", "divorce", "離婚率", "population", 1000, "1.52", "1.55", (MHLW,) * 2),
    ),
    "zh": (
        ("hunan", "birth", "出生率", "population", 1000, "6.00", "5.89", HUNAN),
        ("hunan", "death", "死亡率", "population", 1000, "9.08", "8.93", HUNAN),
        ("hunan", "natural", "人口自然增长率", "population", 1000, "-3.08", "-3.04", HUNAN),
        ("beijing", "birth", "常住人口出生率", "population", 1000, "5.63", "6.09", BEIJING),
        ("beijing", "death", "死亡率", "population", 1000, "6.13", "6.08", BEIJING),
    ),
}
METRICS = {
    "birth": ("births relative to population", "人口に対する出生の割合", "相对人口的出生频率"),
    "death": ("unadjusted mortality", "年齢調整なしの死亡率", "未按年龄调整的死亡率"),
    "standardized": ("age-adjusted mortality", "年齢構成を補正した死亡率", "按年龄结构校正的死亡率"),
    "infant": ("deaths before age one", "1歳未満の死亡の割合", "未满一岁的死亡率"),
    "natural": ("population change from births and deaths", "出生と死亡の差による人口増減率", "出生与死亡之差形成的人口自然变动率"),
    "marriage": ("marriages relative to population", "人口に対する婚姻の割合", "相对人口的结婚频率"),
    "divorce": ("divorces relative to population", "人口に対する離婚の割合", "相对人口的离婚频率"),
}
UNITS = {
    "population": ("residents", "人口", "居民"),
    "standard": ("standard population", "標準人口", "标准人口"),
    "births": ("live births", "出生", "活产"),
    "households": ("households", "世帯", "住户"),
}
LANGUAGES = ("en", "ja", "zh")
FORMATS = (
    ("Population and vital statistics", "Reference year", "Rate basis",
     "The table presents selected rates.", "Read each observation with its own note."),
    ("人口動態統計", "集計年", "分母",
     "主な率を掲載する。", "各指標の注記を参照。"),
    ("人口统计", "统计年份", "计量基准",
     "下文列出主要比率。", "各项使用相应注释。"),
)
NEGATIVE = ("crossed-year", "wrong-denominator", "shared-support", "missing-year", "conflicting-year")


def unit_text(index, kind, base):
    en, ja, zh = UNITS[kind]
    return (f"per {base:,} {en}", f"{ja}{base:,}当たり", f"每{base:,}{zh}")[index]


def query(index, metric, year, value, kind, base, *, alternate=False):
    name = METRICS[metric][index]
    unit = unit_text(index, kind, base)
    if alternate:
        return (f"Which report number gives {value} {unit} for {name} in {year}?",
                f"{value}（{unit}）を{year}年の{name}として記載した資料の番号は？",
                f"哪份报告称{name}在{year}年为{value}（{unit}）？请给出编号。")[index]
    return (f"Which release identifier reports {name} of {value} {unit} in {year}?",
            f"{year}年の{name}が{unit}{value}とする資料の番号は？",
            f"哪份公报称{year}年{name}为{value}（{unit}）？请给出编号。")[index]


def document(index, metric, kind, base, year, value, code, position, control=None):
    title, year_label, unit_label, introduction, bridge = FORMATS[index]
    mark = ("a", "7", "b2")[position % 3]
    # The labels, years and numbers are transcribed. Note anchors, record
    # labels, placement and unreferenced notes are evaluation markup.
    observation = (f"{metric}: {value} [{mark}]" if position % 2 else f"{metric} [{mark}]: {value}")
    year_line = f"[{mark}] {year_label}: {year}"
    unit_line = f"[{mark}] {unit_label}: {unit_text(index, kind, base)}"
    notes = [unit_line]
    if control != "missing-year":
        notes.append(year_line)
    if control == "conflicting-year":
        notes.append(f"[{mark}] {year_label}: {2024 if year == 2023 else 2023}")
    decoys = [f"[z] {year_label}: 2022", f"[z] {unit_label}: {unit_text(index, 'households', 1000)}"]
    lines = [title, introduction, *decoys, observation, "", bridge, "", *notes, f"Record ID: {code}"]
    if position % 3 == 0:
        lines = [title, *notes, introduction, *decoys, "", bridge, "", observation, f"Record ID: {code}"]
    text = "\n".join(lines)
    snippets = [part for part in lines if part in (observation, year_line, unit_line)]
    return text, snippets


def public_annual():
    for s_index, (source_language, series) in enumerate(SERIES.items()):
        for item, (publisher, metric, label, kind, base, first, last, _) in enumerate(series):
            family = f"{publisher}-{metric}"
            codes = [str(4101 + s_index * 100 + item * 2 + n) for n in range(2)]
            docs = [document(s_index, label, kind, base, 2023 + i, value, codes[i], item + i)
                    for i, value in enumerate((first, last))]
            sources = revisions(family, [text for text, _ in docs])
            for q_index, language in enumerate(LANGUAGES):
                for index, value in enumerate((first, last)):
                    scale = (100000 if base == 1000 else 1000) if index else base
                    equivalent = format(Decimal(value) * scale / base, "f")
                    question = query(q_index, metric, 2023 + index, equivalent, kind, scale, alternate=bool(index))
                    ordered = sources if (index + q_index) % 2 else sources[::-1]
                    target = {**sources[index], "snippets": docs[index][1]}
                    row = question_case("equivalent-denominator" if index else "calendar-year", language,
                                        family, ordered, question, codes[index])
                    yield row, family, source_language, target

                control = NEGATIVE[item]
                question = query(q_index, metric, 2023, first, kind, base)
                altered = sources
                if control == "crossed-year":
                    question = query(q_index, metric, 2024, first, kind, base)
                elif control == "wrong-denominator":
                    question = query(q_index, metric, 2023, first, "households", base)
                elif control == "shared-support":
                    twin, _ = document(s_index, label, kind, base, 2023, first, codes[1], item + 1)
                    altered = [sources[0], {**sources[1], "text": twin}]
                else:
                    changed, _ = document(s_index, label, kind, base, 2023, first, codes[0], item, control)
                    altered = [{**sources[0], "text": changed}, sources[1]]
                yield question_case(control, language, family, altered[::-1], question, None), family, source_language, None

                # A distinct comparison uses the original facts with one
                # unsupported condition. This keeps every language pair balanced.
                year = 2025
                question = query(q_index, metric, year, last, kind, base, alternate=True)
                yield question_case("unreported-year", language, family, sources, question, None), family, source_language, None


def public_annual_sources():
    return {
        f"{publisher}-{metric}": {
            "publisher": PUBLISHERS[publisher], "sourceLanguage": language, "series": label,
            "observations": [{"year": 2023 + i, "value": value, "basis": basis, "scale": base, "url": urls[i]}
                             for i, value in enumerate((first, last))],
        }
        for language, series in SERIES.items()
        for publisher, metric, label, basis, base, first, last, urls in series
    }
