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

impl Calendar {
    pub(super) fn header(label: &str) -> Option<Self> {
        let (date, quarter) = match label.split_once(" q") {
            Some((y, q @ ("1" | "2" | "3" | "4"))) => (y, Some(q.parse().ok()?)),
            None => (label, None),
            _ => return None,
        };
        Some(Self {
            year: year(date)?,
            quarter,
        })
    }

    pub(super) fn request(request: &str) -> Option<Self> {
        let mut dates = request
            .split(|c: char| !c.is_ascii_digit())
            .filter_map(year);
        let y = dates.next()?;
        if dates.next().is_some() || Basis::parse(request).ok()?.is_some() {
            return None;
        }
        let mut rest = request.replace(&format!("{y:04}"), " ");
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
        let annual = consume(
            &mut rest,
            &["full year", "whole year", "calendar year", "通年", "全年"],
        )?;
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
        if annual {
            return (!next && !prev).then_some(Self {
                year: y,
                quarter: None,
            });
        }
        let index = quarter? - 1 + i32::from(next) - i32::from(prev);
        Some(Self {
            year: y + index.div_euclid(4),
            quarter: Some(1 + index.rem_euclid(4)),
        })
    }
}
