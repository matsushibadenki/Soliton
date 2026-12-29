//! Resolve bounded header grids without moving or duplicating numeric cells.
use super::{
    bind_metrics, compatible_units, mentions, normalized, numeric_cell, resolve, unique, Calendar,
    Decision, Evidence, Node, Operation,
};

pub(super) fn span(node: Node<'_, '_>, attr: &str) -> Option<usize> {
    let n = node.attribute(attr).unwrap_or("1").parse().ok()?;
    (1..=64).contains(&n).then_some(n)
}

pub(super) fn text(node: Node<'_, '_>) -> Option<String> {
    content(node, node.has_tag_name("th"))
}

pub(super) fn content(node: Node<'_, '_>, header: bool) -> Option<String> {
    let mut s = String::new();
    for n in node.descendants().skip(1) {
        if n.has_tag_name("sup") && header {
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

pub(super) fn columns<'a, 'b>(row: Node<'a, 'b>) -> Option<Vec<Node<'a, 'b>>> {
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
        if !matches!(y.len(), 2 | 4) || !y.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        let year: i32 = y.parse().ok()?;
        let month = i32::from(m.parse::<u8>().ok()?);
        (1..=12).contains(&month).then_some(year * 12 + month - 1)
    };
    let from = month(start)?;
    let to = month(end)?;
    let year = date.year_only()?;
    let expected = if start.trim().split_once('/')?.0.len() == 2 {
        year % 100
    } else {
        year
    };
    if !(0..12).contains(&(to - from))
        || (!cumulative && to - from != 11)
        || from / 12 != expected
        || (!date.fiscal() && from % 12 != 0)
    {
        return None;
    }
    Some(date)
}

// Expand only declared spans within the current row group. Missing cells,
// overlaps, spans across the header/body boundary and ragged rows all fail.
pub(super) fn grid<'a, 'b>(rows: &[Node<'a, 'b>], width: usize) -> Option<Vec<Vec<Node<'a, 'b>>>> {
    if !(1..=36).contains(&width) || !(1..=256).contains(&rows.len()) {
        return None;
    }
    let mut slots = vec![vec![None; width]; rows.len()];
    for (r, &tr) in rows.iter().enumerate() {
        let mut c = 0;
        for cell in columns(tr)? {
            if !(cell.has_tag_name("td") || cell.has_tag_name("th")) {
                return None;
            }
            while c < width && slots[r][c].is_some() {
                c += 1;
            }
            let end = c + span(cell, "colspan")?;
            for row in slots.get_mut(r..r + span(cell, "rowspan")?)? {
                for slot in row.get_mut(c..end)? {
                    if slot.replace(cell).is_some() {
                        return None;
                    }
                }
            }
            c = end;
        }
    }
    slots
        .into_iter()
        .map(|row| row.into_iter().collect())
        .collect()
}

pub(super) fn single(cell: Node<'_, '_>) -> bool {
    span(cell, "rowspan") == Some(1) && span(cell, "colspan") == Some(1)
}

fn row_label(cells: &[Node<'_, '_>]) -> Option<(String, String)> {
    let mut parts = vec![];
    for (i, &cell) in cells.iter().enumerate() {
        if i > 0 && cells[i - 1] == cell {
            continue;
        }
        let label = normalized(&text(cell)?);
        if !label.is_empty() {
            parts.push(label)
        }
    }
    Some((parts.join(" "), parts.last()?.clone()))
}

// One or more label columns followed by Unit, optional Scope, then years.
// A merged Unit or Scope applies exactly to its declared rows.
pub(super) fn unit_rows(
    first: Node<'_, '_>,
    body: &[Node<'_, '_>],
    request: &str,
) -> Option<Decision> {
    let headers = columns(first)?;
    let stub = span(*headers.first()?, "colspan")?;
    if !headers[0].has_tag_name("th")
        || !(2..=4).contains(&stub)
        || span(headers[0], "rowspan")? != 1
        || !headers[1..]
            .iter()
            .all(|&h| h.has_tag_name("th") && single(h))
        || !matches!(
            normalized(&text(*headers.get(1)?)?).as_str(),
            "unit" | "units" | "単位" | "单位"
        )
    {
        return None;
    }
    let scoped = matches!(
        normalized(&text(*headers.get(2)?)?).as_str(),
        "scope" | "coverage" | "範囲" | "范围"
    );
    let start = 2 + usize::from(scoped);
    let labels = headers[start..]
        .iter()
        .map(|&h| text(h).map(|s| normalized(&s)))
        .collect::<Option<Vec<_>>>()?;
    let dates = labels
        .iter()
        .map(|s| Calendar::header(s, ""))
        .collect::<Option<Vec<_>>>()?;
    let offset = stub + 1 + usize::from(scoped);
    let rows = grid(body, offset + dates.len())?;
    let mut names = vec![];
    let mut addresses = vec![];
    let mut units = vec![];
    let mut scopes = vec![];
    for row in &rows {
        if row[stub..offset]
            .iter()
            .any(|&c| span(c, "colspan") != Some(1))
            || row[offset..]
                .iter()
                .any(|&c| !single(c) || !c.has_tag_name("td"))
        {
            return None;
        }
        let (full, leaf) = row_label(&row[..stub])?;
        names.push(if mentions(request, &full) {
            full.clone()
        } else {
            leaf
        });
        addresses.push(full);
        units.push(text(row[stub])?);
        scopes.push(if scoped {
            normalized(&text(row[stub + 1])?)
        } else {
            String::new()
        });
    }
    let (intent, metrics) = bind_metrics(&names, request);
    let mut options = scopes.clone();
    options.retain(|s| !s.is_empty());
    options.sort();
    options.dedup();
    let (intent, selected) = bind_metrics(&options, &intent);
    let (op, residual) = Operation::parse(&intent)?;
    let Some(target) = Calendar::request(&residual, dates.iter().any(Calendar::fiscal)) else {
        return Some(Decision::Ambiguous);
    };
    let Some(col) = unique((0..dates.len()).filter(|&i| dates[i] == target)) else {
        return Some(Decision::Ambiguous);
    };
    if selected.len() > 1 {
        return Some(Decision::Ambiguous);
    }
    let mut indices = vec![];
    for i in metrics {
        let Some(row) = unique((0..rows.len()).filter(|&r| {
            names[r] == names[i] && selected.first().is_none_or(|&k| scopes[r] == options[k])
        })) else {
            return Some(Decision::Ambiguous);
        };
        indices.push(row);
    }
    if indices.len() > 1
        && (!compatible_units(indices.iter().map(|&i| units[i].as_str()))
            || (scoped && !compatible_units(indices.iter().map(|&i| scopes[i].as_str()))))
    {
        return Some(Decision::Ambiguous);
    }
    let mut evidence = vec![];
    for i in indices {
        let value = text(rows[i][offset + col])?;
        if !numeric_cell(&value) {
            return Some(Decision::Ambiguous);
        }
        evidence.push(Evidence {
            address: format!(
                "{} {} | {} | {}",
                addresses[i], scopes[i], units[i], labels[col]
            ),
            value,
        });
    }
    Some(resolve(op, evidence))
}

pub(super) fn lookup(
    headers: &[Node<'_, '_>],
    body: &[Node<'_, '_>],
    request: &str,
) -> Option<Decision> {
    if !(2..=4).contains(&headers.len()) {
        return None;
    }
    let top = columns(headers[0])?;
    let corner = *top.first()?;
    let stub = span(corner, "colspan")?;
    if !corner.has_tag_name("th") || stub > 4 {
        return None;
    }
    let width = top
        .iter()
        .try_fold(0, |w, &c| Some(w + span(c, "colspan")?))?;
    let head = grid(headers, width)?;
    // Some publishers number logical columns in a last header row.
    // A number may span a value and a flag. Never slide into the flag
    // column or interpret it as an additional estimate.
    let numbered = span(corner, "rowspan")? + 1 == headers.len() && headers.len() >= 3;
    let depth = headers.len() - usize::from(numbered);
    if span(corner, "rowspan")? != depth {
        return None;
    }
    let mut slots = vec![];
    if numbered {
        let mut pos = 0;
        for (i, cell) in columns(*headers.last()?)?.into_iter().enumerate() {
            let count = span(cell, "colspan")?;
            if !cell.has_tag_name("th")
                || text(cell)? != (i + 1).to_string()
                || (i == 0 && count != stub)
                || (i > 0
                    && (count > 3
                        || head[..depth]
                            .iter()
                            .any(|r| r[pos..pos + count].iter().any(|&x| x != r[pos]))))
            {
                return None;
            }
            if i > 0 {
                slots.push((pos, count))
            }
            pos += count;
        }
        if pos != width {
            return None;
        }
    } else {
        slots.extend((stub..width).map(|c| (c, 1)));
    }
    let mut dates = vec![];
    let mut keys = vec![];
    for &(c, _) in &slots {
        let mut path = vec![];
        for (i, row) in head[..depth].iter().enumerate() {
            if !row[c].has_tag_name("th") {
                return None;
            }
            if i == 0 || head[i - 1][c] != row[c] {
                path.push(normalized(&text(row[c])?));
            }
        }
        // Keep non-annual columns such as the current month in the grid.
        // They cannot match a year but still occupy their original position.
        let mut date_indices = (0..path.len()).filter(|&i| period(&path[i], true).is_some());
        let idx = date_indices.next().unwrap_or(0);
        if date_indices.next().is_some() || path.len() < 2 {
            return None;
        }
        dates.push(path.remove(idx));
        let key = path
            .iter()
            .map(|s| {
                if s.ends_with(')') {
                    s.split('(').next().unwrap().trim()
                } else {
                    s.as_str()
                }
            })
            .collect::<Vec<_>>();
        if key.iter().any(|s| s.is_empty()) {
            return None;
        }
        keys.push(key.join(" "));
    }
    let mut rows = Vec::new();
    for row in grid(body, width)? {
        if !row[..stub].iter().all(|n| n.has_tag_name("th"))
            || row[stub..]
                .iter()
                .any(|&n| !single(n) || !n.has_tag_name("td"))
        {
            return None;
        }
        if numbered && row.iter().all(|&c| text(c).is_some_and(|s| s.is_empty())) {
            continue;
        }
        let (full, short) = row_label(&row[..stub])?;
        rows.push((full, short, row));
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
    let mut ordinal = None;
    if numbered {
        for i in 0..slots.len() {
            let n = i + 2;
            for label in [
                format!("column {n}"),
                format!("第{n}列"),
                format!("列番号{n}"),
                format!("第{n}栏"),
            ] {
                if mentions(&intent, &label) {
                    if ordinal.replace(i).is_some() {
                        return Some(Decision::Ambiguous);
                    }
                    intent = intent.replace(&label, " ");
                }
            }
        }
    }
    let (op, residual) = Operation::parse(&intent)?;
    let Some(target) = Calendar::request(&residual, true) else {
        return Some(Decision::Ambiguous);
    };
    if selected.len() > 1 || selected.is_empty() && ordinal.is_none() {
        return Some(Decision::Ambiguous);
    }
    let Some(col) = unique((0..dates.len()).filter(|&i| {
        ordinal.is_none_or(|n| n == i)
            && selected.first().is_none_or(|&k| keys[i] == measures[k])
            && period(&dates[i], cumulative).as_ref() == Some(&target)
    })) else {
        return Some(Decision::Ambiguous);
    };
    let (start, count) = slots[col];
    if numbered && indices.len() > 1 {
        return Some(Decision::Ambiguous);
    }
    let mut evidence = Vec::new();
    for i in indices {
        let (name, _, values) = &rows[i];
        if values[start + 1..start + count]
            .iter()
            .any(|&c| !text(c).is_some_and(|s| s.is_empty()))
            || (numbered
                && values[..stub]
                    .iter()
                    .any(|cell| cell.descendants().any(|n| n.has_tag_name("sup"))))
        {
            return Some(Decision::Ambiguous);
        }
        let value = text(values[start])?;
        if names.iter().filter(|n| *n == &names[i]).count() != 1 || !numeric_cell(&value) {
            return Some(Decision::Ambiguous);
        }
        evidence.push(Evidence {
            address: format!("{name} | {} | {}", dates[col], keys[col]),
            value,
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

#[cfg(test)]
mod tests {
    use super::super::table_decision;
    use super::*;

    const HEADER: &str = r#"<table><thead>
    <tr><th rowspan="3">Name</th><th colspan="3">Sales</th><th colspan="2">Returns</th></tr>
    <tr><th colspan="2">FY2030</th><th rowspan="2">CY2030</th><th colspan="2">FY2030</th></tr>
    <tr><th>Count</th><th>Rate</th><th>Count</th><th>Rate</th></tr></thead>
    <tbody><tr><th>West</th><td>14</td><td>12</td><td>31</td><td>8</td><td>9</td></tr>
    <tr><th>East</th><td>22</td><td>15</td><td>11</td><td>2</td><td>3</td></tr></tbody></table>"#;

    #[test]
    fn header_paths_bind_one_measure_and_one_period() {
        for (q, value) in [
            ("Copy West Sales Count for FY2030.", "14"),
            ("2030年度のWestのReturns Rateを転記。", "9"),
            ("请照录2030自然年East的Sales。", "11"),
        ] {
            let Some(Decision::Literal(e)) = table_decision(&format!("{HEADER} {q}")) else {
                panic!("{q}")
            };
            assert_eq!(e.value, value);
        }
        for q in [
            "Copy West Count FY2030.",
            "2030年度のWestのSalesを転記。",
            "请照录2030财年West的Sales Count和Returns Count。",
        ] {
            assert!(
                matches!(
                    table_decision(&format!("{HEADER} {q}")),
                    Some(Decision::Ambiguous)
                ),
                "{q}"
            );
        }
        for invalid in [
            HEADER.replace("rowspan=\"3\"", "rowspan=\"5\""),
            HEADER.replace("<th>Count</th>", "<th colspan=\"2\">Count</th>"),
            HEADER.replace("<td>22</td>", ""),
            HEADER.replace("<td>22</td>", "<td rowspan=\"2\">22</td>"),
        ] {
            assert!(table_decision(&format!("{invalid} Copy East Sales Count FY2030.")).is_none());
        }
        assert!(period("fy2030 (2147483647/1-2147483647/6)", true).is_none());
        assert!(period("fy2030 (1930/1-1930/6)", true).is_none());
        assert!(period("fy2030 (30/2147483647-30/6)", true).is_none());
    }

    const ROWS: &str = r#"<table><thead><tr><th colspan="3">Item</th><th>Unit</th><th>Scope</th><th>FY2031</th></tr></thead>
    <tbody><tr><th rowspan="2">Supply</th><th rowspan="2">Plant</th><th>Day</th><td rowspan="2">MW</td><td rowspan="3">West</td><td>40</td></tr>
    <tr><th>Night</th><td>12</td></tr>
    <tr><th colspan="3">Demand</th><td>mW</td><td>8</td></tr>
    <tr><th colspan="3">Demand</th><td>mW</td><td>East</td><td>5</td></tr></tbody></table>"#;

    #[test]
    fn bind_scope_and_unit_after_expanding_headers() {
        let answer = |q: &str| table_decision(&format!("{ROWS} {q}"));
        assert!(
            matches!(answer("Copy East Demand for FY2031."),Some(Decision::Literal(e)) if e.value=="5")
        );
        assert!(
            matches!(answer("2031年度のSupply Plant DayとNightの平均値を計算。"),Some(Decision::Computed(e)) if e.value=="26")
        );
        for q in [
            "Copy Demand FY2031.",
            "Copy East Night FY2031.",
            "2031年度のWestのDayとDemandの合計。",
            "计算2031财年West的Night与East的Demand之和。",
        ] {
            assert!(matches!(answer(q), Some(Decision::Ambiguous)), "{q}");
        }
    }
}

#[test]
fn numbered_headers_do_not_shift_values_or_consume_flags() {
    use super::table_decision;
    let t = r#"<table><thead>
      <tr><th rowspan="2">Field</th><th>2030-31</th><th colspan="4">2031-32</th></tr>
      <tr><th>Stores</th><th colspan="2">Stores</th><th colspan="2">Other (open) sites</th></tr>
      <tr><th>1</th><th>2</th><th colspan="2">3</th><th colspan="2">4</th></tr>
      </thead><tbody>
      <tr><th>West</th><td>61</td><td>47</td><td>&nbsp;</td><td>27</td><td></td></tr>
      <tr><th>East</th><td>40</td><td>20</td><td>*</td><td>81</td><td></td></tr>
      </tbody></table>"#;
    for (q, v) in [
        ("Copy West Stores for 2031-32 column 3.", "47"),
        ("2031-32年度の第4列のWestを転記。", "27"),
        ("请抄录2030-31年度第2列的East。", "40"),
    ] {
        assert!(
            matches!(table_decision(&format!("{t} {q}")),Some(Decision::Literal(e)) if e.value==v),
            "{q}"
        );
    }
    for q in [
        "Copy West Stores for 2031-32 column 4.",
        "Copy East Stores for 2031-32.",
        "2030-31年度の第3列のWestを転記。",
        "请照录2031-32年度的West。",
    ] {
        assert!(
            matches!(
                table_decision(&format!("{t} {q}")),
                Some(Decision::Ambiguous)
            ),
            "{q}"
        );
    }
    assert!(table_decision(&format!(
        "{} Copy West Stores for 2031-32.",
        t.replace(">4</th>", ">3</th>")
    ))
    .is_none());
}
