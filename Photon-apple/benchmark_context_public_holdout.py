"""Frozen cross-language pilot over excerpts from three public release series."""

from benchmark_context_exact import question_case, revisions


# Metadata records the original publications. Four-digit Record IDs are fixture
# identifiers for the existing PHOTON request format, including the Chinese
# releases whose original index numbers share the same four-digit suffix.
FAMILIES = (
    (
        "bls-shelter", "en", "U.S. Bureau of Labor Statistics",
        (
            ("1662", "USDL-24-1662", "https://www.bls.gov/news.release/archives/cpi_08142024.htm",
             "The shelter index increased 0.4 percent in July.", "Seasonally adjusted CPI-U rose 0.2 percent over the month."),
            ("1864", "USDL-24-1864", "https://www.bls.gov/news.release/archives/cpi_09112024.htm",
             "The shelter index increased 0.5 percent in August.", "Seasonally adjusted CPI-U rose 0.2 percent over the month."),
        ),
        ("0.4", "0.5"),
        {
            "en": ("Which release identifier reports a {}% rise in the index for housing costs?",
                   "Which release identifier reports a 0.2% monthly increase in the seasonally adjusted all-items CPI-U?",
                   "Which release identifier reports a 0.5% drop in the index for housing costs?"),
            "ja": ("住まいにかかる費用の指数が{}％上昇したと報告した資料の番号は？",
                   "季節変動の影響を除いた総合CPI-Uが前月比0.2％上がったとする資料の番号は？",
                   "住まいにかかる費用の指数が0.5％下がったと報告した資料の番号は？"),
            "zh": ("哪份公报称居住成本指数上涨了{}%？请给出编号。",
                   "哪份公报称经季节调整的CPI-U总指数环比上涨0.2%？请给出编号。",
                   "哪份公报称居住成本指数下降了0.5%？请给出编号。"),
        },
    ),
    (
        "stat-jp-labour", "ja", "Statistics Bureau of Japan",
        (
            ("1687", "No.1687", "https://www.stat.go.jp/info/mail/pdf/20240830_no1687.pdf#page=1",
             "完全失業率(季節調整値)は 2.7％と、前月に比べ 0.2 ポイントの上昇。", "就業者数は前年同月を上回った。"),
            ("1697", "No.1697", "https://www.stat.go.jp/info/mail/pdf/20241001_no1697.pdf#page=1",
             "完全失業率(季節調整値)は 2.5％と、前月に比べ 0.2 ポイントの低下。", "就業者数は前年同月を上回った。"),
        ),
        ("2.7", "2.5"),
        {
            "en": ("Which bulletin identifier gives the jobless share of the labour force as {}% after allowing for seasonal patterns?",
                   "Which bulletin identifier says more people were employed than in the same month a year earlier?",
                   "Which bulletin identifier says the seasonally adjusted unemployment rate fell by 2.5 percentage points?"),
            "ja": ("季節による変動をならした上で、職を探している失業者の割合を{}％とした資料の番号は？",
                   "仕事に就いている人が前年の同じ月より増えたとする資料の番号は？",
                   "季節変動の影響を除いた失業率が2.5ポイント下がったとする資料の番号は？"),
            "zh": ("剔除季节波动后，哪份公报给出的劳动力失业比例是{}%？请给出编号。",
                   "哪份公报称就业人数多于上一年同月？请给出编号。",
                   "哪份公报称经季节调整的失业率下降了2.5个百分点？请给出编号。"),
        },
    ),
    (
        "nbs-cn-oil", "zh", "National Bureau of Statistics of China",
        (
            ("3706", "410A04-0402-202408-0006", "https://www.stats.gov.cn/xxgk/sjfb/zxfb2020/202408/t20240815_1955980.html",
             "7月份，规上工业原油产量1790万吨，同比增长3.4%", "规模以上工业原煤产量同比增长2.8%。"),
            ("3806", "410A04-0402-202409-0006", "https://www.stats.gov.cn/xxgk/sjfb/zxfb2020/202409/t20240914_1956480.html",
             "8月份，规上工业原油产量1783万吨，同比增长2.1%", "规模以上工业原煤产量同比增长2.8%。"),
        ),
        ("17.90", "17.83"),
        {
            "en": ("Which bulletin identifier reports that industrial firms above the designated size extracted {} million tonnes of unrefined oil in a month?",
                   "Which bulletin identifier reports 2.8% year-on-year growth in raw coal production?",
                   "Which bulletin identifier reports that industrial firms above the designated size extracted 17.83 million kilograms of unrefined oil in a month?"),
            "ja": ("一定規模以上の工業企業が1か月に採掘した未精製の石油は{}百万トンとする資料の番号は？",
                   "原炭の生産量が前年同月比2.8％増とする資料の番号は？",
                   "一定規模以上の工業企業が1か月に採掘した未精製の石油は17.83百万キログラムとする資料の番号は？"),
            "zh": ("达到统计规模门槛的工业企业，一个月开采了{}百万吨未经炼制的石油。哪份公报这么说，编号是多少？",
                   "哪份公报称原煤产量比上年同期多2.8%？请给出编号。",
                   "达到统计规模门槛的工业企业，一个月开采了17.83百万公斤未经炼制的石油。哪份公报这么说，编号是多少？"),
        },
    ),
)


def public_holdout():
    for family, source_language, _, releases, values, questions in FAMILIES:
        sources = revisions(family, [f"{claim}\n{shared}\nRecord ID: {code}"
                                     for code, _, _, claim, shared in releases])
        for language, (paraphrase, shared, unsupported) in questions.items():
            for index, (source, release, value) in enumerate(zip(sources, releases, values, strict=True)):
                code, _, _, claim, _ = release
                ordered = sources if index else sources[::-1]
                target = {**source, "snippets": (claim,)}
                yield question_case("paraphrase", language, family, ordered,
                                    paraphrase.format(value), code), family, source_language, target
            for category, question, ordered in (
                ("shared-evidence", shared, sources),
                ("unsupported-condition", unsupported, sources[::-1]),
            ):
                yield question_case(category, language, family, ordered, question, None), family, source_language, None


def public_holdout_sources():
    return {
        family: {"publisher": publisher, "sourceLanguage": language, "releases": [
            {"revision": revision, "fixtureId": code, "publicationId": publication_id, "url": url}
            for revision, (code, publication_id, url, _, _) in enumerate(releases, 1)
        ]}
        for family, language, publisher, releases, _, _ in FAMILIES
    }
