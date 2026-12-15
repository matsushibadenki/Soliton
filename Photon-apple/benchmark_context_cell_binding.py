"""Compare quoted table selectors and explicit row and column lookups."""
import argparse
import json
from pathlib import Path

from benchmark_context_exact import question_case, revisions
from benchmark_context_federal import samples as federal_cases
from benchmark_context_jats import samples as jats_cases
from benchmark_context_native_public import ambiguity_cases, samples as native_cases
from benchmark_context_screening import background_cases, extended_cases
from benchmark_context_unicode import samples as unicode_cases

FORM = {
    "en": "Which publication identifier lists `{path}`?",
    "ja": "`{path}` が載る刊行物の識別番号は何ですか？",
    "zh": "列出 `{path}` 的出版物编号是多少？",
}
SPLIT = {
    "en": "Which publication identifier lists `Aug. 2022` under `Seasonally adjusted` for `M1` with `{value}`?",
    "ja": "`Aug. 2022` の `Seasonally adjusted` 欄に `M1` の値が `{value}` と記載されている刊行物の識別番号は何ですか？",
    "zh": "在 `Aug. 2022` 的 `Seasonally adjusted` 栏将 `M1` 记为 `{value}` 的出版物编号是多少？",
}
RELATED = {
    "en": "Which publication identifier lists `{path}` in its table?",
    "ja": "表に `{path}` が記載されている刊行物の識別番号は何ですか？",
    "zh": "表中列出 `{path}` 的出版物编号是多少？",
}
JATS_SPLIT = {
    "en": "Which publication identifier lists `Teachers` under `1974-75` for `Public` with `{value}`?",
    "ja": "`Teachers` の `1974-75` 欄に `Public` の値が `{value}` と記載されている刊行物の識別番号は何ですか？",
    "zh": "在 `Teachers` 的 `1974-75` 栏将 `Public` 记为 `{value}` 的出版物编号是多少？",
}


def binding_cases(federal, jats):
    money, balances = federal["H.6"], federal["H.4.1"]
    library, publishing = jats["JATS 1.3d1"], jats["JATS 1.4"]
    positive = "Seasonally adjusted | M1 | 20,479.7"
    wrong = "Seasonally adjusted | M1 | 20,395.3"
    embedded = money.replace("<td>20,395.3</td>", f"<td>{wrong}</td>", 1)
    if embedded == money:
        raise ValueError("Expected Federal Reserve cell was not present")

    for lang, template in FORM.items():
        for category, pair, question, expected in (
            ("binding-adjusted", (money, balances), template.format(path=positive), "H.6"),
            ("binding-unadjusted", (money, balances),
             template.format(path="Not seasonally adjusted | M1 | 20,395.3"), "H.6"),
            ("binding-reversed-heading", (money, balances), template.format(path=wrong), None),
            ("binding-reversed-learned", (money, balances), RELATED[lang].format(path=wrong), None),
            ("binding-independent-selectors", (money, balances), SPLIT[lang].format(value="20,479.7"), "H.6"),
            ("binding-neighbor-value", (money, balances), SPLIT[lang].format(value="20,395.3"), None),
            ("binding-embedded-delimiters", (embedded, balances), template.format(path=wrong), None),
            ("binding-numeric-only", (money, balances), template.format(path="20,395.3"), None),
            ("binding-jats-public", (library, publishing), JATS_SPLIT[lang].format(value="2,986"), "JATS 1.3d1"),
            ("binding-jats-private-value", (library, publishing), JATS_SPLIT[lang].format(value="1,252"), None),
        ):
            record = "table-binding"
            yield question_case(category, lang, record, revisions(record, pair), question, expected)


ADDRESS = {
    "en": "Which publication identifier lists {value} in row {row} under column {column}?",
    "ja": "{row} 行の {column} 列に {value} と記載されている刊行物の識別番号は何ですか？",
    "zh": "哪份出版物在 {row} 行的 {column} 列列出 {value}？",
}
CURRENT_LABEL = {"en": "Current", "ja": "現行", "zh": "当前"}
CURRENT_QUESTION = {
    "en": "Give me the current identifier.",
    "ja": "現行版の識別番号を転記してください。",
    "zh": "请抄录现行版本的编号。",
}


def selector_cases(federal, jats):
    money, balances = federal["H.6"], federal["H.4.1"]
    author, publishing = jats["JATS 1.3d1"], jats["JATS 1.4"]
    shared = balances.split("\n\n", 1)[0] + "\n\n" + money.split("\n\n", 1)[1]
    truncated = balances.split("\n\n", 1)[0] + "\n\n<table><tr>"
    start, _, rest = money.partition("<tbody>")
    row, _, suffix = rest.partition("</tr>")
    duplicate = f"{start}<tbody>{row}</tr>{row}</tr>{suffix}"
    for language, form in ADDRESS.items():
        quoted = SPLIT[language].format(value="20,479.7")
        row = "Aug. 2022"
        column = "Seasonally adjusted | M1"
        current = CURRENT_LABEL[language]
        question = form.format(row=row, column=column, value="20,479.7")
        for category, pair, prompt, expected in (
            ("selector-short-quoted", (money, balances), quoted, "H.6"),
            ("selector-wrong-short-quoted", (money, balances), quoted.replace("`M1`", "`M2`"), None),
            ("selector-addressed", (money, balances), question, "H.6"),
            ("selector-wrong-column", (money, balances), question.replace("M1", "M2"), None),
            ("selector-jats-addressed", (author, publishing), form.format(
                row="Preschool | Teachers", column="1974-75 | Public", value="2,986"), "JATS 1.3d1"),
            ("selector-reversed-address", (money, balances), form.format(
                row=column, column=row, value="20,479.7"), None),
            ("selector-shared-address", (money, shared), question, None),
            ("selector-truncated-rival", (money, truncated), question, None),
            ("selector-duplicate-cell", (duplicate, balances), question, None),
            ("selector-ambiguous-address", (author, publishing), form.format(
                row="Red", column="Price", value="$5.25"), None),
            ("selector-quoted-scope-label", (money, balances),
             FORM[language].format(path=f"{current} | M1 | 20,479.7"), None),
            ("selector-addressed-scope-label", (money, balances),
             form.format(row=row, column=f"{current} | M1", value="20,479.7"), None),
            ("selector-explicit-revision", (money, balances), CURRENT_QUESTION[language], "H.4.1"),
        ):
            record = "table-selectors"
            yield question_case(category, language, record, revisions(record, pair), prompt, expected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--federal-source-dir", type=Path, required=True)
    parser.add_argument("--jats-source-dir", type=Path, required=True)
    parser.add_argument("--native-source-dir", type=Path)
    parser.add_argument("--unicode-source-dir", type=Path)
    parser.add_argument("--selectors", choices=("include", "only"))
    parser.add_argument("--language", choices=FORM)
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--gateway", type=Path)
    parser.add_argument("--baseline-gateway", type=Path)
    args = parser.parse_args()
    from test_context_passages import evaluate, evaluate_gateway

    federal = json.loads((args.federal_source_dir / "federal-excerpts.json").read_text())
    jats = json.loads((args.jats_source_dir / "jats-excerpts.json").read_text())
    cases = []
    if args.native_source_dir:
        native = json.loads((args.native_source_dir / "native-public-excerpts.json").read_text())
        cases.extend((*extended_cases(), *background_cases(), *native_cases(native), *ambiguity_cases(native)))
    if args.unicode_source_dir:
        unicode = json.loads((args.unicode_source_dir / "unicode-excerpts.json").read_text())
        cases.extend(unicode_cases(unicode))
    if args.native_source_dir or args.unicode_source_dir:
        cases.extend((*federal_cases(federal), *jats_cases(jats)))
    if args.selectors != "only":
        cases.extend(binding_cases(federal, jats))
    if args.selectors:
        cases.extend(selector_cases(federal, jats))
    if args.language:
        cases = [case for case in cases if case[1]["language"] == args.language]
    if args.gateway:
        result = evaluate_gateway(
            args.gateway, reverse=args.reverse, baseline=args.baseline_gateway, samples=cases, warmups=0
        )
    else:
        result = evaluate(reverse=args.reverse, samples=cases)
    print(json.dumps(result, ensure_ascii=False))
