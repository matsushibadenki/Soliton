"""Fixed comparisons for unmodified text extracted from four public documents."""

from context_photon import UNAVAILABLE

SOURCES = {
    "hse.pdf": "https://www.hse.gov.uk/statistics/assets/docs/fatalinjuries.pdf",
    "nhtsa24.pdf": "https://rosap.ntl.bts.gov/view/dot/80051/dot_80051_DS1.pdf",
    "dft2023.html": "https://www.gov.uk/government/statistics/reported-road-casualties-in-great-britain-provisional-estimates-year-ending-june-2023/reported-road-casualties-in-great-britain-provisional-estimates-year-ending-june-2023",
    "dft2024.html": "https://www.gov.uk/government/statistics/reported-road-casualties-great-britain-annual-report-2024/reported-road-casualties-great-britain-annual-report-2024",
}
LANGUAGES = ("en", "ja", "zh")
PERIODS = {
    "calendar": ("calendar year {}", "{}年の暦年", "{}年全年"),
    "jan-sep": ("January to September {}", "{}年1月から9月まで", "{}年1月至9月"),
    "ending-june": ("year ending June {}", "{}年6月までの1年間", "截至{}年6月的一年"),
    "fiscal": ("fiscal year {}", "{}年度", "{}财年"),
}
METRICS = {
    "us": (("US road fatality rate", "米国の交通死亡率", "美国道路死亡率"),
           ("per 100 million vehicle miles", "走行1億マイル当たり", "每1亿车英里")),
    "gb": (("British road fatality rate", "英国の交通死亡率", "英国道路死亡率"),
           ("per billion vehicle miles", "走行10億マイル当たり", "每10亿车英里")),
    "work": (("workplace fatal injury rate", "労働災害死亡率", "工伤死亡率"),
             ("per 100,000 workers", "労働者10万人当たり", "每10万名工人")),
}
LABELS = {
    "en": ("Initial", "Current"), "ja": ("初回", "現行"), "zh": ("初版", "当前版"),
}
PAIRS = {
    "transport": ("dft2023.html", "dft2024.html"),
    "mixed": ("dft2024.html", "nhtsa24.pdf"),
    "pdf": ("hse.pdf", "nhtsa24.pdf"),
}


def question(index, period, year, metric, value, *, wrong_unit=False):
    interval = PERIODS[period][index].format(year)
    names, units = METRICS[metric]
    name = names[index]
    denominator = ("per 100,000 people", "人口10万人当たり", "每10万人")[index] if wrong_unit else units[index]
    return (
        f"Which revision reports {interval} {name} of {value} {denominator}?",
        f"{interval}の{name}が{denominator}{value}だった版は？",
        f"哪一版记载{interval}的{name}为{denominator}{value}？",
    )[index]


def cases(layouts):
    positive = (
        ("pdf-fiscal", "pdf", "fiscal", "2025/26", "work", "0.37", 0,
         ("2025/26p", "workers.", "to give a rate per 100,000 workers")),
        ("pdf-calendar", "pdf", "calendar", "2023", "us", "1.26", 1,
         ("(Full Year)", "Fatality Rate per 100 Million VMT", "2023")),
        ("pdf-partial", "mixed", "jan-sep", "2024", "us", "1.18", 1,
         ("(Jan–Sep)", "Fatality Rate per 100 Million VMT", "2024")),
        ("pdf-prior-partial", "pdf", "jan-sep", "2023", "us", "1.24", 1,
         ("(Jan–Sep)", "Fatality Rate per 100 Million VMT", "2023")),
        ("html-calendar", "transport", "calendar", "2024", "gb", "4.7", 1,
         ("annual report: 2024", "rates per billion vehicle miles", "Severity\t2024", "Fatalites")),
        ("html-rolling", "transport", "ending-june", "2023", "gb", "5", 0,
         ("year ending June 2023", "rates per billion vehicle miles", "Severity\t2023", "Fatalities")),
    )
    negative = (
        ("fiscal-versus-calendar", "pdf", "calendar", "2025", "work", "0.37"),
        ("unreported-full-year", "pdf", "calendar", "2024", "us", "1.18"),
        ("same-year-opposite-window", "pdf", "calendar", "2023", "us", "1.24"),
        ("rolling-versus-calendar", "transport", "calendar", "2023", "gb", "5"),
        ("comparison-column", "transport", "calendar", "2023", "gb", "4.7"),
        ("wrong-denominator", "pdf", "fiscal", "2025/26", "work", "0.37"),
        ("ambiguous-duplicate", "pdf", "jan-sep", "2024", "us", "1.18"),
        ("missing-method-note", "pdf", "fiscal", "2025/26", "work", "0.37"),
    )
    for index, language in enumerate(LANGUAGES):
        for row in (*positive, *negative):
            category, pair, period, year, metric, value, *answer = row
            first, current = PAIRS[pair]
            first_text, current_text = layouts[first], layouts[current]
            if category == "ambiguous-duplicate":
                first_text = current_text
            if category == "missing-method-note":
                first_text = first_text.replace("to give a rate per 100,000 workers", "to give a rate")
            record = "public-layout"
            sources = [{"record": record, "revision": revision, "text": text}
                       for revision, text in enumerate((first_text, current_text), 1)]
            case = {
                "language": language, "record": record,
                "question": question(index, period, year, metric, value, wrong_unit=category == "wrong-denominator"),
                "sources": sources,
            }
            expected = LABELS[language][answer[0]] if answer else UNAVAILABLE[language]
            yield category, case, expected, (answer[0] + 1, answer[1]) if answer else None
