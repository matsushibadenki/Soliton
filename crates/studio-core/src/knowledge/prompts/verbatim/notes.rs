//! Year rows with column-level denominator references. Only explicit, local
//! links are evidence. Never carry a unit across a neighbouring column.
use super::grouped::{columns, content, grid, single, span, text};
use super::{
    bind_metrics, mentions, normalized, numeric_cell, resolve, unique, Calendar, Decision,
    Evidence, Node, Operation,
};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Basis {
    Population,
    LiveBirths,
    OlderPopulation,
    KnownParity,
}

impl Basis {
    fn from_note(note: &str) -> Option<Self> {
        let t = note.replace("1,000", "1000");
        let mut candidates = vec![];
        if t.contains("per 1000 live births") {
            candidates.push(Self::LiveBirths);
        }
        if t.contains("per 1000 usual residence population")
            || t.contains("per 1000 population")
            || t.contains("per 1000 total population")
            || t.contains("total population multiplied by 1000")
        {
            candidates.push(Self::Population);
        }
        if t.contains("population aged 65 and over multiplied by 1000") {
            candidates.push(Self::OlderPopulation);
        }
        if t.contains("live births (excluding those with unstated parity), multiplied by 100.") {
            candidates.push(Self::KnownParity);
        }
        if candidates.len() != 1
            || t.contains("not ")
            || t.contains("except ")
            || t.matches("per ").count() > 1
            || t.contains("per 1000 population aged")
            || t.contains("by 10000")
        {
            return None;
        }
        candidates.pop()
    }

    fn label(self) -> &'static str {
        match self {
            Self::Population => "per 1000 population",
            Self::LiveBirths => "per 1000 live births",
            Self::OlderPopulation => "per 1000 people aged 65+",
            Self::KnownParity => "percent of live births with known parity",
        }
    }

    fn extract(intent: &mut String) -> Result<Option<Self>, ()> {
        *intent = intent.replace("1,000", "1000");
        let mut basis = None;
        for (unit, terms) in [
            (
                Self::LiveBirths,
                &[
                    "per 1000 live births",
                    "per thousand live births",
                    "出生1000人当たり",
                    "出生千人当たり",
                    "活産1000件当たり",
                    "每1000名活产儿",
                    "每千名活产儿",
                    "每千活产",
                ] as &[_],
            ),
            (
                Self::OlderPopulation,
                &[
                    "per 1000 people aged 65 and over",
                    "65歳以上人口1000人当たり",
                    "每1000名65岁及以上人口",
                ],
            ),
            (
                Self::Population,
                &[
                    "per 1000 population",
                    "per 1000 residents",
                    "per thousand residents",
                    "人口1000人当たり",
                    "人口千人当たり",
                    "每1000人",
                    "每千人口",
                    "每千人",
                ],
            ),
            (
                Self::KnownParity,
                &[
                    "percent of live births with known parity",
                    "出産順位が判明した出生の百分率",
                    "已知胎次活产中的百分比",
                ],
            ),
        ] {
            for &term in terms {
                if mentions(intent, term) {
                    if basis.replace(unit).is_some() {
                        return Err(());
                    }
                    *intent = intent.replace(term, " ");
                }
            }
        }
        if [
            "per",
            "aged",
            "percent",
            "percentage",
            "‰",
            "%",
            "％",
            "当たり",
            "あたり",
            "百分率",
            "毎",
            "每",
            "百分比",
            "千分",
        ]
        .iter()
        .any(|s| mentions(intent, s))
        {
            return Err(());
        }
        Ok(basis)
    }
}

fn reference(cell: Node<'_, '_>) -> Option<u16> {
    let mut ids = cell
        .descendants()
        .filter(|n| n.has_tag_name("sup"))
        .map(|n| n.text().unwrap_or("").trim())
        .filter(|s| !s.is_empty());
    let id = ids.next()?.parse().ok()?;
    (id > 0 && ids.next().is_none()).then_some(id)
}

fn note(cell: Node<'_, '_>) -> Option<(u16, String)> {
    let raw = normalized(&content(cell, true)?);
    if cell.descendants().any(|n| n.has_tag_name("sup")) {
        return Some((reference(cell)?, raw));
    }
    // Spreadsheet exports sometimes concatenate the note number and text.
    let end = raw.find(|c: char| !c.is_ascii_digit())?;
    Some((raw[..end].parse().ok()?, raw[end..].to_owned()))
}

fn wide(row: Node<'_, '_>, width: usize) -> bool {
    row.first_element_child().is_some_and(|c| {
        c.next_sibling_element().is_none()
            && span(c, "colspan") == Some(width)
            && span(c, "rowspan") == Some(1)
    })
}

pub(super) fn header_end(rows: &[Node<'_, '_>]) -> Option<usize> {
    // Locate the end of a 1–4 row header by the explicit year stub.
    let end = rows.iter().take(5).position(|row| {
        row.first_element_child()
            .and_then(text)
            .is_some_and(|s| matches!(normalized(&s).as_str(), "year" | "暦年" | "年" | "年份"))
    })?;
    rows[..=end]
        .iter()
        .any(|r| r.descendants().any(|n| n.has_tag_name("sup")))
        .then_some(end)
}

pub(super) fn lookup(rows: &[Node<'_, '_>], end: usize, request: &str) -> Option<Decision> {
    let header = columns(rows[end])?;
    let width = header.len();
    if !(2..=36).contains(&width) || !header.iter().all(|&c| single(c)) {
        return None;
    }
    let first = usize::from(wide(rows[0], width));
    let head = grid(rows.get(first..=end)?, width)?;
    if head.len() > 4 {
        return None;
    }
    let rest = &rows[end + 1..];
    let split = rest
        .iter()
        .position(|&r| wide(r, width))
        .unwrap_or(rest.len());
    let body = grid(&rest[..split], width)?;
    let mut notes = vec![];
    for &r in &rest[split..] {
        if !wide(r, width) {
            return None;
        }
        if let Some(n) = note(r.first_element_child()?) {
            notes.push(n)
        }
    }
    // An explicit table-wide rule about rates covers fields actually
    // labelled "rate". It cannot establish a denominator for all columns:
    // counts, percentages and sub-populations often share this header.
    let table_rate = if first == 1 {
        rows[0]
            .descendants()
            .filter(|node| node.has_tag_name("sup"))
            .filter_map(|n| n.text()?.trim().parse::<u16>().ok())
            .filter(|id| {
                notes.iter().any(|(number, body)| {
                    number == id && body.trim_start().starts_with("rates are calculated per ")
                })
            })
            .collect::<Vec<_>>()
    } else {
        vec![]
    };
    let mut names = vec![];
    let mut paths = vec![];
    for c in 1..width {
        let mut labels = vec![];
        for row in &head {
            let label = normalized(&content(row[c], true)?);
            if !label.is_empty() {
                labels.push(label)
            }
        }
        let path = labels.join(" ");
        names.push(if mentions(request, &path) {
            path.clone()
        } else {
            labels.pop().unwrap_or_default()
        });
        paths.push(path);
    }
    let (mut intent, indices) = bind_metrics(&names, request);
    let Ok(wanted) = Basis::extract(&mut intent) else {
        return Some(Decision::Ambiguous);
    };
    let (op, residual) = Operation::parse(&intent)?;
    let Some(target) = Calendar::request(&residual, false) else {
        return Some(Decision::Ambiguous);
    };
    let years = body
        .iter()
        .map(|r| Calendar::header(&normalized(&text(r[0])?), "year"))
        .collect::<Option<Vec<_>>>()?;
    let Some(r) = unique((0..years.len()).filter(|&r| years[r] == target)) else {
        return Some(Decision::Ambiguous);
    };
    if body.iter().any(|row| !single(row[0])) {
        return Some(Decision::Ambiguous);
    }
    let mut selected = wanted;
    let mut evidence = vec![];
    for i in indices {
        if names.iter().filter(|n| *n == &names[i]).count() != 1 {
            return Some(Decision::Ambiguous);
        }
        let mut marked = head
            .iter()
            .map(|row| row[i + 1])
            .filter(|cell| cell.descendants().any(|n| n.has_tag_name("sup")));
        let reference_id = match marked.next() {
            Some(cell) => reference(cell),
            None if table_rate.len() == 1
                && names[i].ends_with(" rate")
                && ![
                    "mortality",
                    "age",
                    "aged",
                    "percent",
                    "%",
                    "ratio",
                    "infant",
                    "neonatal",
                ]
                .iter()
                .any(|term| mentions(&names[i], term)) =>
            {
                Some(table_rate[0])
            }
            _ => None,
        };
        let Some(id) = reference_id else {
            return Some(Decision::Ambiguous);
        };
        let Some(k) = unique((0..notes.len()).filter(|&k| notes[k].0 == id)) else {
            return Some(Decision::Ambiguous);
        };
        let Some(unit) = Basis::from_note(&notes[k].1) else {
            return Some(Decision::Ambiguous);
        };
        if marked.next().is_some() || selected.replace(unit).is_some_and(|u| u != unit) {
            return Some(Decision::Ambiguous);
        }
        let cell = body[r][i + 1];
        let Some(value) =
            text(cell).filter(|v| single(cell) && cell.has_tag_name("td") && numeric_cell(v))
        else {
            return Some(Decision::Ambiguous);
        };
        evidence.push(Evidence {
            address: format!(
                "{} | {} | note {id} {}",
                paths[i],
                text(body[r][0])?,
                unit.label()
            ),
            value,
        });
    }
    Some(resolve(op, evidence))
}

#[cfg(test)]
mod tests {
    use super::super::{table_decision, Decision};

    const TABLE: &str = r#"<table><thead>
    <tr><th></th><th colspan="3">Annual</th></tr>
    <tr><th></th><th colspan="2">Local</th><th>Other</th></tr>
    <tr><th>Year</th><th>Red<sup>8</sup></th><th><sup>2</sup>Blue</th><th>Green<sup>5</sup></th></tr>
    </thead><tfoot>
    <tr><td colspan="4"><sup>2</sup> Per 1,000 live births.</td></tr>
    <tr><td colspan="4">5Rates per 1,000 population</td></tr>
    <tr><td colspan="4"><sup>8</sup> Per 1,000 population</td></tr>
    </tfoot><tbody>
    <tr><td>2030</td><td>12</td><td>18</td><td>7</td></tr>
    <tr><td>2031</td><td>10</td><td>11</td><td>3</td></tr></tbody></table>"#;

    #[test]
    fn bind_reordered_notes_to_exact_columns() {
        for (q, v) in [
            (
                "Copy Annual Local Red per 1,000 residents for CY2030.",
                "12",
            ),
            ("暦年2031年の出生1,000人当たりのBlueを転記。", "11"),
            ("请摘录2031自然年每千人口的Green。", "3"),
        ] {
            let Some(Decision::Literal(e)) = table_decision(&format!("{TABLE} {q}")) else {
                panic!("{q}")
            };
            assert_eq!(e.value, v);
            assert!(e.address.contains("note "));
        }
        assert!(
            matches!(table_decision(&format!("{TABLE} Sum of Red and Green for CY2030.")),Some(Decision::Computed(e)) if e.value=="19")
        );
        for q in [
            "Copy Blue per 1000 population CY2030.",
            "Copy Blue per 100 live births CY2030.",
            "暦年2030年のRedとBlueの平均値。",
            "请摘录2031自然年每千名活产儿的Green。",
            "Copy Red per 1000 residents per 1000 live births CY2030.",
        ] {
            assert!(
                matches!(
                    table_decision(&format!("{TABLE} {q}")),
                    Some(Decision::Ambiguous)
                ),
                "{q}"
            );
        }
    }

    #[test]
    fn unresolved_or_conflicting_reference_never_borrows_another_unit() {
        for s in [
            TABLE.replace("Red<sup>8", "Red<sup>4"),
            TABLE.replace("5Rates", "8Rates"),
            TABLE.replace("Red<sup>8", "Red<sup>5</sup><sup>8"),
            TABLE.replace(
                "Per 1,000 population",
                "Per 1,000 population or per 1,000 live births",
            ),
            TABLE.replace("Per 1,000 population", "Not per 1,000 population"),
        ] {
            assert!(matches!(
                table_decision(&format!("{s} Copy Red CY2030.")),
                Some(Decision::Ambiguous)
            ));
        }
    }
}

#[test]
fn table_rate_note_does_not_cover_other_measures() {
    use super::table_decision;
    let table = r#"<table><tbody>
      <tr><td colspan="4">By rate<sup>7</sup> in three districts</td></tr>
      <tr><td>Year</td><td>Event rate</td><td>Share</td><td>Infant mortality rate</td></tr>
      <tr><td>2034</td><td>7</td><td>68</td><td>4</td></tr>
      <tr><td colspan="4">7 Rates are calculated per 1,000 population</td></tr>
      </tbody></table>"#;
    let check = |label: &str| {
        table_decision(&format!(
            "{table} Copy {label} per 1000 residents for CY2034."
        ))
    };
    assert!(matches!(check("Event rate"),Some(Decision::Literal(e)) if e.value=="7"));
    assert!(matches!(check("Share"), Some(Decision::Ambiguous)));
    assert!(matches!(
        check("Infant mortality rate"),
        Some(Decision::Ambiguous)
    ));
}
