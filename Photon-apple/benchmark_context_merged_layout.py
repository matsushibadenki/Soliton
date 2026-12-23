"""Publisher table cases with expectations fixed from the original PDF and HTML."""

from benchmark_context_public_layout import LABELS, LANGUAGES
from context_photon import UNAVAILABLE

SOURCES = {
    "statcan-june.pdf": "https://www150.statcan.gc.ca/n1/daily-quotidien/240705/dq240705a-eng.pdf",
    "statcan-july.pdf": "https://www150.statcan.gc.ca/n1/daily-quotidien/240809/dq240809a-eng.pdf",
    "statcan-sept.pdf": "https://www150.statcan.gc.ca/n1/daily-quotidien/241011/dq241011a-eng.pdf",
    "eia-month.html": "https://www.eia.gov/electricity/monthly/epm_table_grapher.php?t=epmt_5_6_a",
    "eia-ytd.html": "https://www.eia.gov/electricity/monthly/epm_table_grapher.php?t=epmt_5_6_b",
}
CANADA = ("statcan-june.pdf", "statcan-sept.pdf")
ENERGY = ("eia-month.html", "eia-ytd.html")
BASIS = "The unemployment rate is the number of unemployed people as a percentage of the labour force (employed and unemployed)."
CANADA_EXPECTATIONS = (
    ("pdf-national", "June", 6, "6.4", 0, "15 years and over, both sexes", "6.2", "6.4",
     ("Canadian overall unemployment rate", "全体の失業率", "总体失业率")),
    ("pdf-prior-month", "August", 8, "14.5", 1, "15 to 24 years, both sexes", "14.5", "13.5",
     ("Canadian youth share without work", "若年層の失業者の割合", "青年失业人口占比")),
    ("pdf-continued", "September", 9, "5.3", 1, "25 to 54 years, women", "5.0", "5.3",
     ("Canadian core-age women's jobless rate", "25～54歳の女性の失業率", "25至54岁妇女失业率")),
    ("pdf-may", "May", 5, "12.6", 0, "15 to 24 years, both sexes", "12.6", "13.5",
     ("Canada's 15–24 age group unemployment rate", "15～24歳の失業率", "15至24岁失业率")),
)
ENERGY_EXPECTATIONS = (
    ("html-month", 2026, "18.64", 0, "Residential", ("US household", "家庭向け", "家庭")),
    ("html-ytd", 2026, "14.07", 1, "Commercial", ("US commercial", "事業所向け", "商业")),
    ("html-prior-year", 2025, "8.53", 0, "Industrial", ("U.S. industrial", "工業用", "制造业")),
    ("html-transport", 2025, "13.87", 1, "Transportation", ("US transportation", "運輸用", "交通")),
)


def canada_question(index, group, month, number, value):
    return (
        f"Which release puts the {group} at {value} percent of the labor force in {month} 2024?",
        f"2024年{number}月のカナダの{group}が労働力人口比で{value}％と示す版は？",
        f"哪一版显示2024年{number}月加拿大{group}占劳动力的{value}%？",
    )[index]


def energy_question(index, group, year, value, ytd):
    elapsed_en = "January through " if ytd else ""
    elapsed_ja = "までの年初来" if ytd else "単月"
    elapsed_zh = f"截至{year}年10月累计" if ytd else f"{year}年10月单月"
    return (
        f"Which table lists the {group} power price at {value} cents per kWh for {elapsed_en}October {year}?",
        f"{year}年10月{elapsed_ja}の米国の{group}電気料金が1kWh当たり{value}セントだった版は？",
        f"哪版列出{elapsed_zh}美国{group}用电价格是每度{value}美分？",
    )[index]


def cases(layouts):
    for index, language in enumerate(LANGUAGES):
        def case(category, names, question, slot=None, snippets=(), transform=None):
            texts = [layouts[name] for name in names]
            if transform:
                source, old, new = transform
                assert old in texts[source]
                texts[source] = texts[source].replace(old, new, 1)
            record = "merged-layout"
            sources = [{"record": record, "revision": revision, "text": text}
                       for revision, text in enumerate(texts, 1)]
            request = {"language": language, "record": record, "question": question, "sources": sources}
            return (category, request, UNAVAILABLE[language] if slot is None else LABELS[language][slot],
                    None if slot is None else (slot + 1, snippets))

        for category, month, number, value, slot, group, first, second, aliases in CANADA_EXPECTATIONS:
            months = "May\tJune" if slot == 0 else "August\tSeptember"
            yield case(category, CANADA, canada_question(index, aliases[index], month, number, value), slot, (
                BASIS, "Labour force characteristics by age group and sex, seasonally adjusted",
                months, "2024\t2024", group, f"Unemployment rate\t{first}\t{second}\t"))
        for category, year, value, slot, sector, aliases in ENERGY_EXPECTATIONS:
            table = "B" if slot else "A"
            date = f"October {year}" + (" YTD" if slot else "")
            yield case(category, ENERGY, energy_question(index, aliases[index], year, value, slot), slot, (
                f"Table 5.6.{table}.", "Cents per Kilowatthour", sector, date, "U.S. Total", value))

        canada = canada_question(index, CANADA_EXPECTATIONS[0][-1][index], "June", 6, "6.4")
        energy = energy_question(index, ENERGY_EXPECTATIONS[0][-1][index], 2026, "18.64", False)
        yield case("pdf-both-releases", ("statcan-june.pdf", "statcan-july.pdf"), canada)
        yield case("pdf-only-standard-error-footnote", CANADA, canada, transform=(0, BASIS, ""))
        yield case("pdf-missing-continuation", CANADA, canada,
                   transform=(1, "Table 1 - continued", "Table 2 - continued"))
        bad_unit = canada.replace(("of the labor force", "労働力人口比で", "占劳动力的")[index],
                                  ("of the population", "全人口比で", "占总人口的")[index])
        yield case("pdf-population-denominator", CANADA, bad_unit)
        std_error = canada_question(index, CANADA_EXPECTATIONS[0][-1][index], "June", 6, "0.1")
        yield case("pdf-standard-error-column", CANADA, std_error)
        mixed_period = energy_question(index, ENERGY_EXPECTATIONS[0][-1][index], 2026, "18.64", True)
        yield case("html-wrong-period", ENERGY, mixed_period)
        other_sector = energy_question(index, ENERGY_EXPECTATIONS[1][-1][index], 2026, "18.64", False)
        yield case("html-neighbor-sector", ENERGY, other_sector)
        yield case("html-missing-energy-denominator", ENERGY, energy,
                   transform=(0, "Cents per Kilowatthour", "Cents"))
        yield case("html-conflicting-merged-header", ENERGY, energy,
                   transform=(0, "Residential\tResidential", "Commercial\tResidential"))
        yield case("html-incomplete-total-row", ENERGY, energy, transform=(1, "\t17.21\t", "\t--\t"))
