"""Evaluate table numbers and note attachment against published BTS table data."""

import argparse
import json
from pathlib import Path

from benchmark_context_cell_binding import binding_cases, selector_cases
from benchmark_context_exact import question_case, revisions
from benchmark_context_federal import samples as federal_cases
from benchmark_context_jats import samples as jats_cases
from benchmark_context_native_public import ambiguity_cases, samples as native_cases
from benchmark_context_screening import background_cases, extended_cases
from benchmark_context_unicode import samples as unicode_cases

SOURCES = {
    "BTS Table 1-11": "https://www.bts.gov/archive/publications/national_transportation_statistics/table_01_11_mfd",
    "BTS Table 2-1-3": (
        "https://www.bts.gov/archive/publications/transportation_statistics_annual_report/"
        "2008/chapter_02/table_02_01_03"
    ),
}

# Source labels and factual values are from the published tables. The compact
# HTML expresses the source's row groups and superscript markers as spans and
# local links. The selected footnotes are paraphrased.
NTS_BODY = (
    '<table><thead><tr><th></th><th>1995</th><th>1996</th><th>1997</th><th>1998</th>'
    '<th>1999</th><th>2000</th><th>2001</th><th>2002</th><th>2003</th><th>2004</th>'
    '<th>2005</th><th>2006</th><th>2007</th><th>2008</th><th>2009</th><th>2010</th><th>2011</th></tr></thead>'
    '<tbody><tr><th colspan="18">Transit</th></tr>'
    '<tr><th>Motor bus<a href="#g"><sup>g</sup></a></th><td>67,107</td><td>53,339</td><td>54,946</td>'
    '<td>55,661</td><td>57,352</td><td>58,578</td><td>60,256</td><td>60,719</td><td>61,659</td><td>61,318</td>'
    '<td>62,284</td><td>64,025</td><td>63,359</td><td>63,151</td><td>63,343</td><td>63,108</td><td>61,127</td></tr>'
    '<tr><th>Light rail cars<a href="#h"><sup>h</sup></a></th><td>1,048</td><td>1,097</td><td>1,062</td>'
    '<td>1,061</td><td>1,160</td><td>1,306</td><td>1,359</td><td>1,448</td><td>1,482</td><td>1,622</td>'
    '<td>1,645</td><td>1,801</td><td>1,802</td><td>1,948</td><td>2,059</td><td>2,096</td><td>2,284</td></tr>'
    '</tbody></table>'
    '<li id="g">From 2011, the count for Motor bus covers Bus Rapid Transit and commuter bus service.</li>'
    '<li id="h">Starting in 2011, the Light rail cars category also counts Hybrid Rail and streetcar services.</li>'
)

ANNUAL_BODY = (
    '<table><thead><tr><th></th><th>1995</th><th>1996</th><th>1997</th><th>1998</th>'
    '<th>1999</th><th>2000</th><th>2001</th><th>2002</th><th>2003</th><th>2004</th>'
    '<th>2005</th><th>2006</th></tr></thead><tbody><tr><th colspan="13">Transit</th></tr>'
    '<tr><th>Motor bus</th><td>67,107</td><td>71,678</td><td>72,770</td><td>72,142</td>'
    '<td>74,228</td><td>75,013</td><td>76,075</td><td>76,190</td><td>77,328</td><td>81,033</td>'
    '<td>82,027</td><td>(P) 83,080</td></tr>'
    '<tr><th>Light rail cars</th><td>1,048</td><td>1,114</td><td>1,078</td><td>1,076</td>'
    '<td>1,180</td><td>1,327</td><td>1,371</td><td>1,448</td><td>1,482</td><td>1,622</td>'
    '<td>1,645</td><td>(P) 1,801</td></tr>'
    '<tr><th colspan="13">Water</th></tr>'
    '<tr><th>Oceangoing steam and motor ships<a href="#a"><sup>a</sup></a></th>'
    '<td>512</td><td>509</td><td>495</td><td>473</td><td>470</td><td>461</td>'
    '<td>454</td><td>443</td><td>416</td><td>412</td><td>357</td><td>286</td></tr></tbody></table>'
    '<li id="a">In 2006, vessels were counted above 10,000 deadweight tons, up from 1,000 deadweight tons.</li>'
    '<p>The series cites National Transportation Statistics, table 1-11.</p>'
)

NTS = "Bureau of Transportation Statistics - Table 1-11: U.S. transport vehicle counts\n\n"
ANNUAL = "Bureau of Transportation Statistics - Table 2-1-3: U.S. transport vehicle counts, 1995–2006\n\n"
JATS = "Journal Publishing Tag Library NISO JATS Version 1.4 (ANSI/NISO)\n\n"
JATS_OTHER = "Article Authoring Tag Library NISO JATS Version 1.3d1\n\n"
LINKED = '<a href="#g"><sup>g</sup></a>'

NOTES = {
    "en": (
        "Which publication identifier links `{label}` to `{note}` in a footnote?",
        "Which table has a footnote for {label} mentioning {note}?",
    ),
    "ja": (
        "`{label}` の脚注に `{note}` とある刊行物の識別番号は何ですか？",
        "{label} を補足する脚注に {note} とある表の番号は何ですか？",
    ),
    "zh": (
        "把 `{label}` 与脚注中的 `{note}` 关联起来的出版物编号是多少？",
        "哪张表的 {label} 脚注提到了 {note}？",
    ),
}
YEAR = {
    "en": "Which table records {value} for Transit | Light rail cars in {year}?",
    "ja": "{year}年の Transit | Light rail cars が {value} と載っている表の番号は何ですか？",
    "zh": "哪张表把 {year} 年的 Transit | Light rail cars 记为 {value}？",
}


def bts_cases():
    nts, annual = NTS + NTS_BODY, ANNUAL + ANNUAL_BODY
    jats_table = (
        '<table><thead><tr><th>Colour</th><th>Price</th></tr></thead><tbody>'
        '<tr><th>Blue<xref ref-type="table-fn" rid="n">a</xref></th><td>12.50</td></tr>'
        '<tr><th>Red</th><td>10.00</td></tr></tbody></table>'
    )
    jats = JATS + jats_table + '<fn id="n">Red colors are available in the seasonal assortment.</fn>'
    jats_other = JATS_OTHER + jats_table + '<fn id="n">Stock clearance.</fn>'
    broken = annual.replace("<th>Motor bus</th>", f"<th>Motor bus{LINKED}</th>")
    wrong_note = nts.replace('Motor bus covers', 'Light rail cars covers')
    shared_note = broken + '<li id="g">Bus Rapid Transit</li>'
    second_table = (
        '<table><thead><tr><th></th><th>1996</th></tr></thead><tbody>'
        '<tr><th colspan="2">Transit</th></tr><tr><th>Light rail cars</th><td>1,097</td></tr></tbody></table>'
    )
    long_duplicate = nts + second_table
    duplicate_note = nts.replace('</tbody>', f'<tr><th>Motor bus{LINKED}</th><td>U</td></tr></tbody>')
    value_link = '<xref ref-type="table-fn" rid="n">a</xref>'
    value_note = jats_table.replace(value_link, "").replace("12.50</td>", f"12.50{value_link}</td>")
    note_only = JATS + value_note + '<fn id="n">Blue</fn>'
    for language, (quoted, bare) in NOTES.items():
        target = bare.format(label="Motor bus", note="Bus Rapid Transit")
        year = YEAR[language]
        for category, pair, question, expected in (
            ("bts-quoted-linked-note", (nts, annual), quoted.format(label="Motor bus", note="Bus Rapid Transit"), "BTS Table 1-11"),
            ("bts-unquoted-linked-note", (nts, annual), target, "BTS Table 1-11"),
            ("bts-rival-note", (nts, annual), bare.format(label="Oceangoing steam and motor ships",
                                                          note="10,000 deadweight tons"), "BTS Table 2-1-3"),
            ("bts-other-label", (wrong_note, annual), bare.format(label="Light rail cars", note="Bus Rapid Transit"), None),
            ("bts-dangling-link", (nts, broken), target, None),
            ("bts-shared-note", (nts, shared_note), target, None),
            ("bts-duplicate-note-attachment", (duplicate_note, annual), target, None),
            ("bts-distinct-year-left", (nts, annual), year.format(year=1996, value="1,097"), "BTS Table 1-11"),
            ("bts-distinct-year-right", (nts, annual), year.format(year=1996, value="1,114"), "BTS Table 2-1-3"),
            ("bts-shared-year", (nts, annual), year.format(year=1995, value="1,048"), None),
            ("bts-wrong-year", (nts, annual), year.format(year=1997, value="1,114"), None),
            ("bts-repeated-coordinate", (long_duplicate, annual), year.format(year=1996, value="1,097"), None),
            ("jats-note-text-as-label", (jats, jats_other), quoted.format(label="Red", note="seasonal assortment"), None),
            ("jats-label-as-note-text", (note_only, jats_other), quoted.format(label="Blue", note="12.50"), None),
            ("jats-unquoted-linked-note", (jats, jats_other), bare.format(label="Blue", note="seasonal assortment"), "JATS 1.4"),
        ):
            yield question_case(category, language, "public-table", revisions("public-table", pair), question, expected)


def previous_cases(cache):
    native = json.loads((cache / "native-public-excerpts.json").read_text())
    unicode = json.loads((cache / "unicode-excerpts.json").read_text())
    federal = json.loads((cache / "federal-excerpts.json").read_text())
    jats = json.loads((cache / "jats-excerpts.json").read_text())
    return [
        *extended_cases(), *background_cases(), *native_cases(native), *ambiguity_cases(native),
        *unicode_cases(unicode), *federal_cases(federal), *jats_cases(jats),
        *binding_cases(federal, jats), *selector_cases(federal, jats),
    ]


if __name__ == "__main__":
    from test_context_passages import evaluate, evaluate_gateway

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous-cache", type=Path)
    parser.add_argument("--language", choices=NOTES)
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--gateway", type=Path)
    parser.add_argument("--baseline-gateway", type=Path)
    args = parser.parse_args()
    cases = previous_cases(args.previous_cache) if args.previous_cache else []
    cases.extend(bts_cases())
    if args.language:
        cases = [case for case in cases if case[1]["language"] == args.language]
    if args.gateway:
        result = evaluate_gateway(args.gateway, reverse=args.reverse, baseline=args.baseline_gateway,
                                  samples=cases, warmups=0)
    else:
        result = evaluate(reverse=args.reverse, samples=cases)
    print(json.dumps(result, ensure_ascii=False))
