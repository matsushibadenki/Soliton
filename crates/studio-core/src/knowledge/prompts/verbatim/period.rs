//! Resolve a single comparison basis or calendar period, never a computed rate.
use super::mentions;

#[derive(PartialEq, Debug, Clone, Copy)]
pub(super) enum Basis {
    Previous,
    YearAgo,
}

impl Basis {
    pub(super) fn parse(text: &str) -> Result<Option<Self>, ()> {
        let has = |terms: &[&str]| terms.iter().any(|term| mentions(text, term));
        let previous = has(&[
            "qoq",
            "previous quarter",
            "quarter on quarter",
            "quarter-on-quarter",
            "preceding quarter",
            "prior quarter",
            "preceding three months",
            "previous three months",
            "前期比",
            "前四半期比",
            "前の四半期",
            "直前の四半期",
            "前の3か月",
            "环比",
            "上个季度",
            "上一季度",
            "上季度",
        ]);
        let annual = has(&[
            "yoy",
            "year-on-year",
            "year on year",
            "same quarter of the previous year",
            "same quarter last year",
            "corresponding quarter a year ago",
            "same quarter a year ago",
            "前年同期",
            "前年の同じ四半期",
            "一年前の同じ四半期",
            "同比",
            "去年同期",
            "去年同一季度",
        ]);
        match (previous, annual) {
            (true, true) => Err(()),
            (true, false) => Ok(Some(Self::Previous)),
            (false, true) => Ok(Some(Self::YearAgo)),
            _ => Ok(None),
        }
    }
}

#[derive(Debug, PartialEq)]
pub(super) struct Calendar {
    fiscal: bool,
    // Keep a printed year range distinct from a single year. A publisher
    // may name a fiscal year after either endpoint.
    range: bool,
    year: i32,
    quarter: Option<i32>,
}

fn year(text: &str) -> Option<i32> {
    (text.len() == 4 && text.bytes().all(|c| c.is_ascii_digit()))
        .then(|| text.parse().ok())
        .flatten()
}

// Remove one complete expression. Reject a second expression, including
// overlapping alternatives with different meanings.
fn consume(text: &mut String, terms: &[&str]) -> Option<bool> {
    let mut found = false;
    for term in terms {
        if mentions(text, term) {
            if found || text.matches(term).count() != 1 {
                return None;
            }
            *text = text.replacen(term, " ", 1);
            found = true;
        }
    }
    Some(found)
}

fn strip_basis(text: &mut String) -> Option<Option<bool>> {
    for (term, alias) in [
        ("fiscal year (fy)", "fy"),
        ("financial year (fy)", "fy"),
        ("calendar year (cy)", "cy"),
    ] {
        if text.contains(term) {
            *text = text.replace(term, alias);
        }
    }
    let mut kind = None;
    for (fiscal, terms) in [
        (
            true,
            &[
                "fiscal year",
                "financial year",
                "会計年度",
                "会计年度",
                "财政年度",
                "财年",
                "年度",
                "fy",
            ][..],
        ),
        (
            false,
            &["calendar year", "暦年", "公历年", "自然年", "日历年", "cy"][..],
        ),
    ] {
        for term in terms {
            if mentions(text, term) {
                if kind.replace(fiscal).is_some() || text.matches(term).count() != 1 {
                    return None;
                }
                *text = text.replacen(term, " ", 1);
            }
        }
    }
    Some(kind)
}

fn date(text: &mut String) -> Option<(i32, bool)> {
    let raw = text
        .split(|c: char| !c.is_ascii_digit())
        .find(|d| year(d).is_some())?;
    let y = year(raw)?;
    let at = text.find(raw)?;
    let tail = &text[at + 4..];
    let mut end = at + 4;
    if let Some(tail) = tail.strip_prefix(['/', '-', '–']) {
        let n = tail.bytes().take_while(u8::is_ascii_digit).count();
        let through = tail[..n].parse::<i32>().ok()?;
        if !matches!((n,through),(2,x) if x==(y+1)%100) && !(n == 4 && through == y + 1) {
            return None;
        }
        end = text.len() - tail.len() + n;
    }
    text.replace_range(at..end, " ");
    Some((y, end > at + 4))
}

fn separate_codes(text: &str) -> String {
    let mut result = String::new();
    for (i, c) in text.char_indices() {
        if c.is_ascii_digit() && (text[..i].ends_with("fy") || text[..i].ends_with("cy")) {
            result.push(' ');
        }
        result.push(c);
    }
    result
}

impl Calendar {
    pub(super) fn year_only(&self) -> Option<i32> {
        (!self.range && self.quarter.is_none()).then_some(self.year)
    }

    pub(super) fn basis_label(label: &str) -> Option<bool> {
        let mut rest = label.to_owned();
        let fiscal = strip_basis(&mut rest)??;
        rest.trim().is_empty().then_some(fiscal)
    }

    pub(super) fn fiscal(&self) -> bool {
        self.fiscal
    }
    pub(super) fn header(label: &str, stub: &str) -> Option<Self> {
        let mut rest = separate_codes(label);
        let (y, range) = date(&mut rest)?;
        let explicit = strip_basis(&mut rest)?;
        rest = rest.replace(['(', ')'], " ");
        let implied = match stub {
            "fiscal year" | "financial year" | "fy" | "年度" | "会計年度" | "财年" | "财政年度" => {
                Some(true)
            }
            "calendar year" | "cy" | "暦年" | "自然年" => Some(false),
            _ => None,
        };
        if implied.is_some() && explicit.is_some() && implied != explicit {
            return None;
        }
        let fiscal = explicit.or(implied).unwrap_or(range);
        if range && !fiscal {
            return None;
        }
        let quarter = match rest.trim().trim_matches('年').trim() {
            "" => None,
            "q1" => Some(1),
            "q2" => Some(2),
            "q3" => Some(3),
            "q4" => Some(4),
            _ => return None,
        };
        Some(Self {
            fiscal,
            range,
            year: y,
            quarter,
        })
    }

    pub(super) fn request(request: &str, mixed: bool) -> Option<Self> {
        if Basis::parse(request).ok()?.is_some() {
            return None;
        }
        let mut rest = separate_codes(request);
        let (y, range) = date(&mut rest)?;
        let kind = strip_basis(&mut rest)?;
        if mixed && kind.is_none() && !range {
            return None;
        }
        let fiscal = kind.unwrap_or(range);
        if range && !fiscal {
            return None;
        }
        // Fiscal quarter boundaries depend on the issuer. Never map calendar
        // months to a fiscal quarter without an explicit calendar.
        if fiscal && (rest.contains('月') || mentions(&rest, "months")) {
            return None;
        }
        let next = consume(
            &mut rest,
            &[
                "one quarter after",
                "the quarter after",
                "の次の四半期",
                "の翌四半期",
                "的下一季度",
            ],
        )?;
        let prev = consume(
            &mut rest,
            &["one quarter before", "the quarter before", "的前一季度"],
        )?;
        if next && prev {
            return None;
        }
        let annual = consume(&mut rest, &["full year", "whole year", "通年", "全年"])?;
        let mut quarter = None;
        for (i, (start, end, ordinal, ideograph)) in [
            ("january", "march", "first", "一"),
            ("april", "june", "second", "二"),
            ("july", "september", "third", "三"),
            ("october", "december", "fourth", "四"),
        ]
        .into_iter()
        .enumerate()
        {
            let q = i as i32 + 1;
            let a = q * 3 - 2;
            let b = q * 3;
            let mut terms = vec![
                format!("q{q}"),
                format!("{ordinal} quarter"),
                format!("quarter ending in {end}"),
                format!("quarter ending {end}"),
                format!("{b}月に終わる四半期"),
                format!("{b}月结束的季度"),
            ];
            for num in [q.to_string(), ideograph.into()] {
                terms.extend([format!("第{num}季度"), format!("第{num}四半期")]);
            }
            for sep in [" to ", " through ", "–", "-"] {
                terms.push(format!("{start}{sep}{end}"));
            }
            for sep in ["から", "至", "到", "〜", "～", "–", "-"] {
                terms.extend([format!("{a}月{sep}{b}月"), format!("{a}{sep}{b}月")]);
            }
            if q == 1 {
                terms.extend(
                    [
                        "first three months",
                        "最初の3か月",
                        "最初の三か月",
                        "头三个月",
                        "前三个月",
                    ]
                    .map(String::from),
                );
            }
            if q == 4 {
                terms.extend(
                    [
                        "final quarter",
                        "last quarter",
                        "最後の四半期",
                        "最后一个季度",
                    ]
                    .map(String::from),
                );
            }
            let refs = terms.iter().map(String::as_str).collect::<Vec<_>>();
            if consume(&mut rest, &refs)? && (annual || quarter.replace(q).is_some()) {
                return None;
            }
        }
        // Do not silently discard residual dates, unsupported offsets or fiscal qualifiers.
        if rest.chars().any(|c| c.is_numeric())
            || [
                "quarter",
                "months",
                "月",
                "季度",
                "四半期",
                "年度",
                "fiscal",
                "financial",
                "半期",
                "半年",
                "next",
                "previous",
                "january",
                "february",
                "march",
                "april",
                "may",
                "june",
                "july",
                "august",
                "september",
                "october",
                "november",
                "december",
            ]
            .iter()
            .any(|s| mentions(&rest, s))
        {
            return None;
        }
        if quarter.is_none() && (annual || kind.is_some() || range) {
            return (!next && !prev).then_some(Self {
                fiscal,
                range,
                year: y,
                quarter: None,
            });
        }
        if fiscal
            && (next
                || prev
                || request.contains("ending")
                || request.contains(" through ")
                || request.contains(" to ")
                || [
                    "january",
                    "march",
                    "april",
                    "june",
                    "july",
                    "september",
                    "october",
                    "december",
                ]
                .iter()
                .any(|s| mentions(request, s)))
        {
            return None;
        }
        let index = quarter? - 1 + i32::from(next) - i32::from(prev);
        Some(Self {
            fiscal,
            range,
            year: y + index.div_euclid(4),
            quarter: Some(1 + index.rem_euclid(4)),
        })
    }
}
