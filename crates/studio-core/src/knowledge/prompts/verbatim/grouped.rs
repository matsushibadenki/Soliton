//! Narrow two-level tables with one or two stub columns and a second
//! header row of measures repeated under the periods in the first row.
use super::{
    bind_metrics, mentions, normalized, numeric_cell, resolve, unique, Calendar, Decision,
    Evidence, Node, Operation,
};

fn span(node: Node<'_, '_>, attr: &str) -> Option<usize> {
    let n = node.attribute(attr).unwrap_or("1").parse().ok()?;
    (1..=64).contains(&n).then_some(n)
}

fn text(node: Node<'_, '_>) -> Option<String> {
    let mut s = String::new();
    for n in node.descendants().skip(1) {
        if n.has_tag_name("sup") && node.has_tag_name("th") {
            continue;
        }
        if n.is_text() {
            if !n.ancestors().any(|p| p.has_tag_name("sup")) {
                s.push_str(n.text()?);
            }
        } else if n.has_tag_name("br") {
            s.push(' ');
        } else if !["span", "strong", "b", "abbr", "em"]
            .iter()
            .any(|&t| n.has_tag_name(t))
        {
            return None;
        }
    }
    Some(s.trim().to_owned())
}

fn columns<'a, 'b>(row: Node<'a, 'b>) -> Option<Vec<Node<'a, 'b>>> {
    row.has_tag_name("tr")
        .then(|| row.children().filter(Node::is_element).collect())
}

// A partial-year column is eligible only if the question explicitly asks
// for the cumulative figure. Never substitute it for a completed year.
fn period(label: &str, cumulative: bool) -> Option<Calendar> {
    let Some((base, range)) = label.split_once('(') else {
        return Calendar::header(label, "");
    };
    let date = Calendar::header(base.trim(), "")?;
    let (start, end) = range
        .strip_suffix(')')?
        .split_once(['-', '–', '～', '〜'])?;
    let month = |s: &str| -> Option<i32> {
        let (y, m) = s.trim().split_once('/')?;
        let year: i32 = y.parse().ok()?;
        let month: i32 = m.parse().ok()?;
        (1..=12).contains(&month).then_some(year * 12 + month - 1)
    };
    let from = month(start)?;
    let to = month(end)?;
    if !(0..12).contains(&(to - from))
        || (!cumulative && to - from != 11)
        || from / 12 % 100 != date.year_only()? % 100
        || (!date.fiscal() && from % 12 != 0)
    {
        return None;
    }
    Some(date)
}

pub(super) fn lookup(
    first: Node<'_, '_>,
    second: Node<'_, '_>,
    body: Node<'_, '_>,
    request: &str,
) -> Option<Decision> {
    let top = columns(first)?;
    let corner = *top.first()?;
    let stub = span(corner, "colspan")?;
    if !corner.has_tag_name("th") || span(corner, "rowspan")? != 2 || stub > 2 {
        return None;
    }
    let mut dates = Vec::new();
    for &h in &top[1..] {
        if !h.has_tag_name("th") || span(h, "rowspan")? != 1 {
            return None;
        }
        dates.extend(std::iter::repeat_n(
            normalized(&text(h)?),
            span(h, "colspan")?,
        ));
        if dates.len() > 32 {
            return None;
        }
    }
    let mut keys = Vec::new();
    for h in columns(second)? {
        if !h.has_tag_name("th") || span(h, "rowspan")? != 1 || span(h, "colspan")? != 1 {
            return None;
        }
        let s = normalized(&text(h)?);
        keys.push(s.split('(').next()?.trim().to_owned());
    }
    if keys.len() != dates.len() || keys.iter().any(String::is_empty) {
        return None;
    }
    let mut rows = Vec::new();
    let mut remaining = 0;
    let mut group = String::new();
    for tr in body.children().filter(Node::is_element) {
        let cells = columns(tr)?;
        let mut iter = cells.iter().copied();
        let name = if remaining > 0 {
            remaining -= 1;
            let h = iter.next()?;
            if !h.has_tag_name("th") || span(h, "colspan")? != 1 || span(h, "rowspan")? != 1 {
                return None;
            }
            text(h)?
        } else {
            let h = iter.next()?;
            if !h.has_tag_name("th") {
                return None;
            }
            let w = span(h, "colspan")?;
            remaining = span(h, "rowspan")? - 1;
            if w == stub && remaining == 0 {
                group.clear();
                text(h)?
            } else if stub == 2 && w == 1 {
                group = text(h)?;
                let item = iter.next()?;
                if !item.has_tag_name("th")
                    || span(item, "colspan")? != 1
                    || span(item, "rowspan")? != 1
                {
                    return None;
                }
                text(item)?
            } else {
                return None;
            }
        };
        let mut values = Vec::new();
        for td in iter {
            if !td.has_tag_name("td") || span(td, "rowspan")? != 1 || span(td, "colspan")? != 1 {
                return None;
            }
            values.push(text(td)?);
        }
        if name.is_empty() || values.len() != keys.len() {
            return None;
        }
        rows.push((
            normalized(&format!("{group} {name}")),
            normalized(&name),
            values,
        ));
    }
    if remaining > 0 || rows.is_empty() {
        return None;
    }
    let names: Vec<_> = rows
        .iter()
        .map(|(full, short, _)| {
            if mentions(request, full) {
                full.clone()
            } else {
                short.clone()
            }
        })
        .collect();
    let (mut intent, indices) = bind_metrics(&names, request);
    let mut measures = keys.clone();
    measures.sort();
    measures.dedup();
    let (masked, selected) = bind_metrics(&measures, &intent);
    intent = masked;
    let mut cumulative = false;
    for word in [
        "year to date",
        "year-to-date",
        "to date",
        "ytd",
        "累計",
        "累计",
        "截至目前",
    ] {
        if mentions(&intent, word) {
            cumulative = true;
            intent = intent.replace(word, " ");
        }
    }
    let (op, residual) = Operation::parse(&intent)?;
    let Some(target) = Calendar::request(&residual, true) else {
        return Some(Decision::Ambiguous);
    };
    let Some(key) = unique(selected) else {
        return Some(Decision::Ambiguous);
    };
    let Some(col) = unique((0..dates.len()).filter(|&i| {
        keys[i] == measures[key] && period(&dates[i], cumulative).as_ref() == Some(&target)
    })) else {
        return Some(Decision::Ambiguous);
    };
    let mut evidence = Vec::new();
    for i in indices {
        let (name, _, values) = &rows[i];
        if names.iter().filter(|n| *n == &names[i]).count() != 1 || !numeric_cell(&values[col]) {
            return Some(Decision::Ambiguous);
        }
        evidence.push(Evidence {
            address: format!("{name} | {} | {}", dates[col], keys[col]),
            value: values[col].clone(),
        });
    }
    Some(resolve(op, evidence))
}

#[test]
fn separate_measure_period_and_row_group() {
    use super::table_decision;
    let table = r#"<table><colgroup><col width="12"><col></colgroup><thead><tr><th colspan="2" rowspan="2">Metric</th><th colspan="2">FY2031<br>(31/4-31/8)</th><th colspan="2">CY2031 (31/1-31/8)</th></tr><tr><th>Count</th><th>Rate</th><th>Count</th><th>Rate</th></tr></thead><tbody><tr><th rowspan="2">West</th><th>Flow</th><td>20</td><td>7</td><td>31</td><td>9</td></tr><tr><th>Total</th><td>42</td><td>5</td><td>50</td><td>1</td></tr><tr><th>East</th><th>Total</th><td>3</td><td>8</td><td>6</td><td>2</td></tr></tbody></table>"#;
    for (q, v) in [
        ("Copy West Total count FY2031 YTD.", "42"),
        ("2031暦年の累計、East TotalのRateを転記。", "2"),
        ("请照录2031财年累计Flow的Count。", "20"),
    ] {
        let Some(Decision::Literal(e)) = table_decision(&format!("{table} {q}")) else {
            panic!("{q}")
        };
        assert_eq!(e.value, v);
    }
    for q in [
        "Copy West Total count FY2031.",
        "Copy Total count FY2031 YTD.",
        "Copy Flow FY2031 YTD.",
        "Copy Flow rate 2031 YTD.",
    ] {
        assert!(
            matches!(
                table_decision(&format!("{table} {q}")),
                Some(Decision::Ambiguous)
            ),
            "{q}"
        );
    }
}
