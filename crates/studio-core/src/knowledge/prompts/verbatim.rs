//! Input-only extraction for literal transcriptions. Ambiguity disables both
//! the copy hint and the sign constraint. No question metadata enters here.
mod arithmetic;
mod grouped;
mod notes;
mod period;
use arithmetic::Operation;
use period::{Basis, Calendar};
use roxmltree::{Document, Node};

fn literal(value: &str) -> bool {
    let number = value.strip_prefix(['+', '-', '−']).unwrap_or(value);
    let digits = |s: &str| !s.is_empty() && s.bytes().all(|c| c.is_ascii_digit());
    number.len() <= 20
        && number.split_once('.').map_or_else(
            || digits(number),
            |(whole, fraction)| digits(whole) && digits(fraction),
        )
}

fn normalized(s: &str) -> String {
    s.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_ascii_lowercase()
}

fn label_positions<'a>(request: &'a str, label: &'a str) -> impl Iterator<Item = usize> + 'a {
    let word = |c: char| c.is_ascii_alphanumeric() || matches!(c, '_' | '-');
    request.match_indices(label).filter_map(move |(i, _)| {
        (!label.is_empty()
            && !(label.starts_with(word) && request[..i].ends_with(word)
                || label.ends_with(word) && request[i + label.len()..].starts_with(word)))
        .then_some(i)
    })
}

fn mentions(request: &str, label: &str) -> bool {
    label_positions(request, label).next().is_some()
}

// Bind complete metric names before interpreting the surrounding verbs.
// Keep offsets stable so that a substring such as "Total" in "Total cost"
// cannot select two rows. Never mask a separate negation or calculation.
fn bind_metrics(axis: &[String], request: &str) -> (String, Vec<usize>) {
    let mut residual = request.to_owned();
    let mut bound = vec![];
    let mut order: Vec<_> = (0..axis.len()).collect();
    order.sort_by_key(|&i| std::cmp::Reverse(axis[i].len()));
    let operator = |s: &str| {
        matches!(
            s,
            "average"
                | "total"
                | "sum"
                | "mean"
                | "平均"
                | "平均值"
                | "平均値"
                | "合計"
                | "合计"
                | "总计"
                | "总和"
        )
    };
    let operands = axis
        .iter()
        .filter(|s| !operator(s) && mentions(request, s))
        .count();
    for i in order {
        let label = &axis[i];
        if operator(label) && operands >= 2 {
            continue;
        }
        let positions: Vec<_> = label_positions(&residual, label).collect();
        if positions.is_empty() {
            continue;
        }
        bound.push(i);
        let mask = "#".repeat(label.len());
        for start in positions {
            residual.replace_range(start..start + label.len(), &mask);
        }
    }
    (residual, bound)
}

fn transcription(request: &str) -> bool {
    if request.len() > 320 || request.contains(['<', '>', '\n', '\r', '+', '=', '%']) {
        return false;
    }
    // Match intent separately from the field. Exclude transformations,
    // alternatives, negation and follow-up instructions.
    let cleaned = request
        .replace("表計算", "表")
        .replace("数値以外は不要", "数値のみ")
        .replace("数字以外は不要", "数字のみ");
    let request = cleaned.as_str();
    let any = |terms: &[&str]| terms.iter().any(|s| mentions(request, s));
    !any(&[
        "twice",
        "half",
        "halve",
        "increase",
        "decrease",
        "ratio",
        "product of",
        "divided",
        "dividing",
        "multiplied",
        "rounding",
        "rounded",
        "scaled",
        "subtracting",
        "then",
        "both",
        "neither",
        "unless",
        "no sign",
        "半分",
        "割っ",
        "増や",
        "減ら",
        "合算",
        "と両方",
        "せず",
        "しないで",
        "一半",
        "翻番",
        "缩小",
        "之和",
        "之差",
        "相加",
        "减半",
        "增长",
        "不要把",
        "分别",
        "两个",
        "或",
        "compute",
        "calculate",
        "divide",
        "double",
        "truncate",
        "strip",
        "excluding",
        "discard",
        "flip",
        "without its sign",
        "drop",
        "without a sign",
        "unsigned",
        "マイナスを",
        "符号を消",
        "削って",
        "逆に",
        "抜きで",
        "しない",
        "しなく",
        "不要写",
        "不要符号",
        "删",
        "舍弃",
        "相反数",
        "不带",
        "不要照",
        "not",
        "never",
        "do not",
        "don’t",
        "remove",
        "negate",
        "multiply",
        "subtract",
        "without sign",
        "reverse",
        "average",
        "times",
        "don't",
        "except",
        "instead",
        "ignore",
        "or",
        "and then",
        "plus",
        "add",
        "sum",
        "minus",
        "difference",
        "change to",
        "round",
        "convert",
        "compare",
        "total",
        "without the sign",
        "absolute",
        "omit",
        "ではなく",
        "以外",
        "除",
        "ないで",
        "不要な",
        "ずに計算",
        "符号を変",
        "符号なし",
        "符号を省",
        "省い",
        "変換",
        "合計",
        "引い",
        "かけて",
        "倍",
        "平均",
        "計算",
        "差",
        "丸め",
        "四捨五入",
        "足し",
        "加算",
        "換算",
        "絶対値",
        "または",
        "もしくは",
        "不是",
        "而非",
        "别抄",
        "不要抄",
        "不要保留",
        "去掉",
        "去除",
        "忽略",
        "合计",
        "总和",
        "相减",
        "加",
        "减去",
        "乘",
        "无符号",
        "不抄",
        "禁止",
        "不含",
        "计算",
        "换算",
        "四舍五入",
        "绝对值",
        "或者",
    ]) && any(&[
        "paste back",
        "read back",
        "as displayed",
        "reproduce",
        "quote",
        "original sign",
        "preserve the notation",
        "printed figure",
        "what is printed",
        "見たまま",
        "抜き出",
        "書き方",
        "記号込み",
        "照着",
        "带符号",
        "写法",
        "填入",
        "copy",
        "transcribe",
        "literal",
        "verbatim",
        "exactly",
        "as printed",
        "as written",
        "as shown",
        "unchanged",
        "unmodified",
        "転記",
        "写",
        "原文",
        "表記",
        "記載",
        "そのまま",
        "通り",
        "どおり",
        "抄",
        "原样",
        "原文",
        "原始",
        "摘录",
        "照录",
        "照搬",
        "如实",
    ])
}

fn unique(indices: impl IntoIterator<Item = usize>) -> Option<usize> {
    let mut iter = indices.into_iter();
    let only = iter.next()?;
    iter.next().is_none().then_some(only)
}

fn column(labels: &[String], request: &str) -> Option<usize> {
    if !(2..=16).contains(&labels.len())
        || labels.iter().enumerate().any(|(i, s)| {
            s.is_empty()
                || labels[..i].contains(s)
                || !s.chars().all(|c| c.is_alphanumeric() || " -_".contains(c))
        })
    {
        return None;
    }
    let (_, indices) = bind_metrics(labels, request);
    let col = unique(indices)?;
    // Permit digits in a named column but no additional amounts.
    (!request
        .replace(&labels[col], "")
        .chars()
        .any(|c| c.is_ascii_digit()))
    .then_some(col)
}

#[derive(Debug, PartialEq)]
pub(super) struct Evidence {
    pub address: String,
    pub value: String,
}
impl Evidence {
    pub fn hint(&self) -> String {
        format!("Copy exactly: {}", self.value)
    }
}

pub(super) fn column_copy(prompt: &str) -> Option<Evidence> {
    if prompt.len() > 768 || prompt.contains(['\r', '\n']) {
        return None;
    }
    let prompt = prompt.trim();
    let (row, request) = prompt
        .split_once('。')
        .or_else(|| prompt.split_once(". "))?;
    let request = normalized(request);
    let mut labels = Vec::new();
    let mut values = Vec::new();
    for (i, field) in row.split(['|', ';', '；']).enumerate() {
        if i == 0 && !field.trim().is_empty() && !field.contains([':', '：']) {
            continue;
        }
        let (label, value) = field.split_once([':', '：'])?;
        if !literal(value.trim()) || labels.len() == 8 {
            return None;
        }
        labels.push(normalized(label));
        values.push(value.trim());
    }
    let (intent, _) = bind_metrics(&labels, &request);
    if !transcription(&intent) {
        return None;
    }
    let col = column(&labels, &request)?;
    Some(Evidence {
        address: labels[col].clone(),
        value: values[col].into(),
    })
}

// Only complete, flat, XML-compatible tables with a single column-header
// row and an explicit stub column. Never interpret arbitrary page markup.
fn cells(row: Node<'_, '_>, header: bool) -> Option<Vec<String>> {
    if !row.has_tag_name("tr") {
        return None;
    }
    let mut out = Vec::new();
    for cell in row.children().filter(Node::is_element) {
        let stub = out.is_empty();
        if !(cell.has_tag_name("td") || ((header || out.is_empty()) && cell.has_tag_name("th")))
            || ["rowspan", "colspan"]
                .iter()
                .any(|&k| cell.attribute(k).is_some_and(|v| v != "1"))
            || cell.descendants().skip(1).any(|n| {
                !n.is_text()
                    && !(stub
                        && n.has_tag_name("sup")
                        && n.text().is_some_and(|s| {
                            !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit())
                        }))
                    && ![
                        "strong", "span", "b", "em", "abbr", "br", "p", "i", "div", "a", "sub",
                    ]
                    .iter()
                    .any(|&tag| n.has_tag_name(tag))
            })
        {
            return None;
        }
        let text = cell
            .descendants()
            .filter_map(|n| {
                if n.ancestors().any(|a| a.has_tag_name("sup")) {
                    None
                } else if n.has_tag_name("br") {
                    Some(" ")
                } else if n.is_text() {
                    n.text()
                } else {
                    None
                }
            })
            .collect::<String>();
        out.push(text.trim().to_owned());
    }
    Some(out)
}

fn numeric_cell(value: &str) -> bool {
    if literal(value) {
        return true;
    }
    let whole = value
        .split('.')
        .next()
        .unwrap_or("")
        .trim_start_matches(['+', '-', '−']);
    let mut groups = whole.split(',');
    value.contains(',')
        && whole.contains(',')
        && !value.split_once('.').is_some_and(|(_, f)| f.contains(','))
        && (1..=3).contains(&groups.next().unwrap_or("").len())
        && groups.all(|s| s.len() == 3)
        && literal(&value.replace(',', ""))
}

pub(super) enum Decision {
    Literal(Evidence),
    Computed(Evidence),
    Ambiguous,
}

// Unit symbols are case-sensitive. Preserve the original spelling through
// label matching, including scale prefixes (mW and MW differ by 10^9).
fn compatible_units<'a>(mut units: impl Iterator<Item = &'a str>) -> bool {
    let Some(first) = units.next() else {
        return false;
    };
    let missing = matches!(
        normalized(first).as_str(),
        "" | "-" | "–" | "—" | "…" | ".." | "..." | "n/a" | "na" | "unknown" | "不明" | "未知"
    );
    !missing && units.all(|other| first.split_whitespace().eq(other.split_whitespace()))
}

fn periods(axis: &[String], stub: &str) -> Option<Vec<Option<Calendar>>> {
    let parsed: Vec<_> = axis.iter().map(|s| Calendar::header(s, stub)).collect();
    if parsed.iter().all(Option::is_none) {
        return None;
    }
    Some(parsed)
}

pub(super) fn table_decision(prompt: &str) -> Option<Decision> {
    if prompt.len() > crate::knowledge::TABLE_BYTES {
        return None;
    }
    let (source, request) = prompt.trim().split_once("</table>")?;
    let request = normalized(request);
    if request.len() > 320 || request.contains(['<', '>']) {
        return None;
    }
    let mut html = format!("{source}</table>")
        .replace("&nbsp;", "&#160;")
        .replace("&minus;", "&#8722;")
        .replace("&ndash;", "&#8211;")
        .replace("<br>", "<br/>");
    // Unclosed HTML column declarations are void elements. Keep them
    // inside colgroup and let the XML parser validate all other markup.
    if html.contains("<colgroup") {
        let ends = html
            .match_indices("<col")
            .filter_map(|(i, _)| {
                let rest = &html[i + 4..];
                if !rest.starts_with(char::is_whitespace) && !rest.starts_with('>') {
                    return None;
                }
                let end = i + 4 + rest.find('>')?;
                (!html[..end].ends_with('/')).then_some(end)
            })
            .collect::<Vec<_>>();
        for end in ends.into_iter().rev() {
            html.insert(end, '/');
        }
    }
    // An HTML footer may omit its end tag. Some spreadsheet exporters
    // instead repeat the opening tag at the end. Repair only that exact
    // terminal shape without changing the original or accepting extra rows.
    if html.ends_with("</tr><tfoot></table>")
        && html.matches("<tfoot>").count() == 2
        && !html.contains("</tfoot>")
        && html.contains("</tbody><tfoot><tr")
    {
        html.insert(html.len() - "</table>".len() - "<tfoot>".len() + 1, '/');
    }
    let doc = Document::parse(&html).ok()?;
    let table = doc.root_element();
    if !table.has_tag_name("table")
        || table.descendants().skip(1).any(|n| {
            n.has_tag_name("table") || n.has_tag_name("script") || n.has_attribute("hidden")
        })
    {
        return None;
    }
    let mut flat = Vec::new();
    let (mut head, mut body, mut foot) = (None, None, None);
    for group in table.children().filter(Node::is_element) {
        match group.tag_name().name() {
            "thead" if head.is_none() => head = Some(group),
            "tbody" if body.is_none() => body = Some(group),
            "tr" => flat.push(group),
            "tfoot" if foot.is_none() => foot = Some(group),
            "colgroup" | "caption" => (),
            _ => return None,
        }
    }
    // Some spreadsheet exports place the title, header rows, years and
    // numbered notes in a single body. Others split the notes into tfoot.
    if table.descendants().any(|n| n.has_tag_name("sup")) {
        let mut lines: Vec<_> = head
            .into_iter()
            .chain(body)
            .flat_map(|n| n.children().filter(Node::is_element))
            .collect();
        if !flat.is_empty() && !lines.is_empty() {
            return None;
        }
        lines.extend_from_slice(&flat);
        if let Some(end) = notes::header_end(&lines) {
            if let Some(footer) = foot {
                lines.extend(footer.children().filter(Node::is_element));
            }
            return notes::lookup(&lines, end, &request);
        }
    }
    let (first, rows) = match (head, body) {
        (Some(head), Some(body)) if flat.is_empty() => {
            let headers: Vec<_> = head.children().filter(Node::is_element).collect();
            let first = *headers.first()?;
            let rows: Vec<_> = body.children().filter(Node::is_element).collect();
            if headers.len() > 1 {
                return grouped::lookup(&headers, &rows, &request);
            }
            if first
                .first_element_child()?
                .attribute("colspan")
                .is_some_and(|w| w != "1")
            {
                return grouped::unit_rows(first, &rows, &request);
            }
            (first, rows)
        }
        (None, Some(body)) if flat.is_empty() => {
            let mut rows = body.children().filter(Node::is_element);
            (rows.next()?, rows.collect())
        }
        (None, None) if flat.len() >= 2 => (flat.remove(0), flat),
        _ => return None,
    };
    let mut header = cells(first, true)?;
    if !(2..=17).contains(&header.len()) {
        return None;
    }
    let mut values = Vec::new();
    for row in rows {
        let fields = cells(row, false)?;
        if fields.len() != header.len() || fields[0].is_empty() {
            return None;
        }
        values.push(fields);
    }
    // A repeated Unit column anchors a fresh header and date axis. Never
    // fill a missing fiscal year from a different group, even for the same
    // printed year. Model-year blocks are separate and unsupported.
    let unit_header = |row: &[String]| {
        row.len() >= 3
            && matches!(
                normalized(&row[1]).as_str(),
                "unit" | "units" | "単位" | "单位"
            )
    };
    let mut sectioned = false;
    let mut row_units = None;
    if unit_header(&header) {
        let mut groups = vec![(header, Vec::new())];
        let mut metrics = Vec::new();
        let mut owner = Vec::new();
        for row in values {
            if unit_header(&row) {
                groups.push((row, Vec::new()));
            } else {
                metrics.push(normalized(&row[0]));
                owner.push(groups.len() - 1);
                groups.last_mut()?.1.push(row);
            }
        }
        sectioned = groups.len() > 1;
        let (intent, matched) = bind_metrics(&metrics, &request);
        let mut selected = matched.iter().map(|&i| owner[i]);
        let Some(index) = selected.next() else {
            Operation::parse(&intent)?;
            return Some(Decision::Ambiguous);
        };
        if selected.any(|i| i != index) {
            Operation::parse(&intent)?;
            return Some(Decision::Ambiguous);
        }
        (header, values) = groups.swap_remove(index);
        if sectioned
            && !header[2..]
                .iter()
                .all(|s| Calendar::header(&normalized(s), "").is_some())
        {
            Operation::parse(&intent)?;
            return Some(Decision::Ambiguous);
        }
        header.remove(1);
        row_units = Some(
            values
                .iter_mut()
                .map(|row| row.remove(1))
                .collect::<Vec<_>>(),
        );
    }
    let labels = header[1..]
        .iter()
        .map(|s| normalized(s))
        .collect::<Vec<_>>();
    let names = values
        .iter()
        .map(|row| normalized(&row[0]))
        .collect::<Vec<_>>();
    // Other fields may have text or units. Validate the selected cell(s)
    // at extraction, without relaxing the rectangular shape constraints.
    let stub = normalized(&header[0]);
    let cols = periods(&labels, &stub);
    let rows = periods(&names, &stub);
    let cell = |row: usize, col: usize| Evidence {
        address: format!("{} | {}", values[row][0], header[col + 1]),
        value: values[row][col + 1].clone(),
    };
    let (axis, dates, transposed) = match (cols, rows) {
        (Some(p), None) => (&names, p, false),
        (None, Some(p)) => (&labels, p, true),
        (None, None) => {
            let (intent, _) = bind_metrics(&labels, &request);
            let (op, _) = Operation::parse(&intent)?;
            if op != Operation::Copy {
                return None;
            }
            let basis = Basis::parse(&request).ok()?;
            let col = column(&labels, &request)?;
            let row = unique((0..names.len()).filter(|&i| match basis {
                Some(b) => Basis::parse(&names[i]) == Ok(Some(b)),
                None => mentions(&request, &names[i]),
            }))?;
            let e = cell(row, col);
            return numeric_cell(&e.value).then_some(Decision::Literal(e));
        }
        _ => return None,
    };
    // Some year tables put the basis on the opposite axis from the year.
    // An explicit FY/CY selection is mandatory in this layout.
    if let Some(kinds) = axis
        .iter()
        .map(|s| Calendar::basis_label(s))
        .collect::<Option<Vec<_>>>()
    {
        if kinds.contains(&true) && kinds.contains(&false) {
            let (op, residual) = Operation::parse(&request)?;
            let Some(target) = Calendar::request(&residual, true) else {
                return Some(Decision::Ambiguous);
            };
            let Some(year) = target.year_only() else {
                return Some(Decision::Ambiguous);
            };
            let period = unique(
                (0..dates.len())
                    .filter(|&i| dates[i].as_ref().and_then(Calendar::year_only) == Some(year)),
            );
            let metric = unique((0..kinds.len()).filter(|&i| kinds[i] == target.fiscal()));
            let (Some(period), Some(i)) = (period, metric) else {
                return Some(Decision::Ambiguous);
            };
            let e = if transposed {
                cell(period, i)
            } else {
                cell(i, period)
            };
            if !numeric_cell(&e.value) {
                return Some(Decision::Ambiguous);
            }
            return Some(resolve(op, vec![e]));
        }
    }
    let (intent, indices) = bind_metrics(axis, &request);
    let (op, residual) = Operation::parse(&intent)?;
    if dates.iter().any(Option::is_none) {
        return Some(Decision::Ambiguous);
    }
    let mixed =
        dates.iter().flatten().any(Calendar::fiscal) && dates.iter().flatten().any(|p| !p.fiscal());
    let Some(target) = Calendar::request(&residual, mixed || sectioned) else {
        return Some(Decision::Ambiguous);
    };
    let Some(period) = unique((0..dates.len()).filter(|&i| dates[i].as_ref() == Some(&target)))
    else {
        return Some(Decision::Ambiguous);
    };
    // Only compare the actual operands. A shorter unselected label such
    // as "Power" inside "Peak Power" must not contribute its unit.
    if !transposed && indices.len() > 1 {
        if let Some(units) = row_units {
            if !compatible_units(indices.iter().map(|&i| units[i].as_str())) {
                return Some(Decision::Ambiguous);
            }
        }
    }
    let mut matches = Vec::new();
    for i in indices {
        if axis.iter().filter(|s| *s == &axis[i]).count() != 1 {
            return Some(Decision::Ambiguous);
        }
        let e = if transposed {
            cell(period, i)
        } else {
            cell(i, period)
        };
        if !numeric_cell(&e.value) {
            return Some(Decision::Ambiguous);
        }
        matches.push(e);
    }
    Some(resolve(op, matches))
}

fn resolve(op: Operation, matches: Vec<Evidence>) -> Decision {
    match op.resolve(matches) {
        Some(e) if op == Operation::Copy => Decision::Literal(e),
        Some(e) => Decision::Computed(e),
        None => Decision::Ambiguous,
    }
}

#[cfg(test)]
fn html_copy(prompt: &str) -> Option<Evidence> {
    match table_decision(prompt)? {
        Decision::Literal(e) => Some(e),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const TABLE: &str = r#"<table><caption>Survey</caption><thead><tr><th></th><th>West</th><th>East</th></tr></thead><tfoot><tr><td colspan="3">West +99.0</td></tr></tfoot><tbody><tr><th>Previous quarter</th><td>+3.20</td><td>&minus;1.0</td></tr><tr><td>Same quarter of the previous year</td><td>-3.0</td><td>0.0</td></tr></tbody></table>"#;
    const FLAT: &str = "<table><colgroup><col/></colgroup><tr><th>Region</th><th>2030 Q1</th><th>2030 Q2</th><th>2030</th></tr><tr><th>West</th><td>−0.20</td><td>+0.30</td><td>0.1</td></tr><tr><th>East</th><td>2</td><td>1</td><td>3</td></tr></table>";

    const MIXED: &str = "<table><tbody><tr><th>Period</th><th>Blue</th><th>Red</th></tr><tr><td>FY2031</td><td><strong>−1.50</strong></td><td>3</td></tr><tr><td>CY 2031</td><td>+2.50</td><td>1,200</td></tr><tr><td>FY 2031–32</td><td>1</td><td>0.01</td></tr></tbody></table>";

    #[test]
    fn units_apply_to_bound_operands_and_retain_case() {
        let table = |a: &str, b: &str| {
            format!(
                "<table><tr><th>Item</th><th>Unit</th><th>2032</th></tr>
          <tr><th>Power</th><td>kW</td><td>9</td></tr>
          <tr><th>Peak Power</th><td>{a}</td><td>12</td></tr>
          <tr><th>Base</th><td>{b}</td><td>6</td></tr></table>"
            )
        };
        for q in [
            "Sum of Peak Power and Base for CY2032.",
            "2032暦年のPeak PowerとBaseの平均値を計算。",
            "计算2032自然年Peak Power与Base的差的绝对值。",
        ] {
            for (a, b) in [
                ("MW", "mW"),
                ("kg", "g"),
                ("", ""),
                ("—", "—"),
                ("N/A", "N/A"),
            ] {
                assert!(
                    matches!(
                        table_decision(&format!("{} {q}", table(a, b))),
                        Some(Decision::Ambiguous)
                    ),
                    "{a} {b} {q}"
                );
            }
            assert!(
                matches!(
                    table_decision(&format!("{} {q}", table("MW", "MW"))),
                    Some(Decision::Computed(_))
                ),
                "{q}"
            );
        }
        // No overlapping label here. Lowercasing used to permit 9 MW + 6 mW.
        for unit in ["mW", "mw"] {
            let t = table("MW", unit).replace("kW", "MW");
            assert!(matches!(
                table_decision(&format!("{t} Sum of Power and Base for CY2032.")),
                Some(Decision::Ambiguous)
            ));
        }
        let source = table("mW", "MW");
        assert_eq!(
            html_copy(&format!("{source} Copy Peak Power for CY2032."))
                .unwrap()
                .value,
            "12"
        );
    }

    #[test]
    fn recover_only_a_terminal_repeated_footer_tag() {
        let body=format!("<table class='{}'><tbody><tr><th>Year</th><th>North</th></tr><tr><th>2031</th><td>2</td></tr></tbody>", "a".repeat(46000));
        let query = |extra: &str| {
            format!(
                "{body}<tfoot><tr><td>North 9</td></tr><tfoot>{extra}</table> Copy North CY2031."
            )
        };
        assert_eq!(html_copy(&query("")).unwrap().value, "2");
        assert!(html_copy(&query("<tr><td>3</td></tr>")).is_none());
    }

    #[test]
    fn repeated_headers_bind_dates_local_to_each_section() {
        let t="<table><tbody><tr><td>Goods</td><td>Unit</td><td>CY2030</td></tr><tr><td>Total sales <sup>1</sup></td><td>kg</td><td>21</td></tr><tr><td>Fleet</td><td>Unit</td><td>MY2030</td></tr><tr><td>Cars</td><td>#</td><td>91</td></tr><tr><td>Power</td><td>Unit</td><td>FY2030</td></tr><tr><td>Average demand</td><td>MW</td><td>17</td></tr><tr><td>Water</td><td>litres</td><td>7</td></tr></tbody></table>";
        for (q, v) in [
            ("Copy Total sales for CY2030.", "21"),
            ("2030年度のAverage demandを転記。", "17"),
            ("请照录2030自然年的Total sales。", "21"),
        ] {
            assert_eq!(html_copy(&format!("{t} {q}")).unwrap().value, v);
        }
        for q in [
            "Copy Cars for CY2030.",
            "Copy Total sales for FY2030.",
            "Copy Average demand for full year 2030.",
            "Sum of Average demand and Water for FY2030.",
            "Copy Water and Total sales in CY2030.",
        ] {
            assert!(
                matches!(
                    table_decision(&format!("{t} {q}")),
                    Some(Decision::Ambiguous)
                ),
                "{q}"
            );
        }
        let long = t.replace("<tbody>", &format!("<tbody class='{}'>", "x".repeat(13000)));
        assert!(html_copy(&format!("{long} Copy Water for FY2030.")).is_some());
        assert!(html_copy(&format!(
            "{} Copy Water for FY2030.",
            long.replace("xxx", "xxxxxxxxxxxxxxxxxx")
        ))
        .is_none());
    }

    #[test]
    fn period_and_basis_can_be_on_separate_axes() {
        let t="<table><tr><th>Year</th><th>Fiscal year</th><th>Calendar year</th></tr><tr><th>2033</th><td>1</td><td>7</td></tr></table>";
        for (q, v) in [
            ("Copy CY2033.", "7"),
            ("2033年度を転記。", "1"),
            ("请抄录2033自然年的值。", "7"),
        ] {
            assert_eq!(html_copy(&format!("{t} {q}")).unwrap().value, v);
        }
        assert!(matches!(
            table_decision(&format!("{t} Copy 2033.")),
            Some(Decision::Ambiguous)
        ));
    }

    #[test]
    fn distinguish_reported_metrics_from_two_operand_operations() {
        let t="<table><tr><th>Metric</th><th>2032 (FY)</th><th>CY<br>2032</th></tr><tr><th>Quarterly average of Payments</th><td>621</td><td>63</td></tr><tr><th>Total</th><td>17</td><td>11</td></tr><tr><th>Average</th><td>11</td><td>5</td></tr><tr><th>North</th><td>1</td><td>3.1</td></tr><tr><th>South</th><td>−1.1</td><td>4</td></tr></table>";
        for (q, v) in [
            ("Copy Quarterly average of Payments for FY2032.", "621"),
            ("2032暦年のTotalをそのまま転記。", "11"),
            ("请照录2032财年的Average。", "11"),
        ] {
            assert_eq!(html_copy(&format!("{t} {q}")).unwrap().value, v);
        }
        for (q, v) in [
            (
                "Calculate the average of North and South in FY2032.",
                "-0.05",
            ),
            ("暦年2032年のNorthとSouthの合計を計算して。", "7.1"),
            ("计算2032自然年North与South的平均值。", "3.55"),
            ("Double Quarterly average of Payments in CY2032.", "126"),
            ("Compute the total of North and South for FY2032.", "-0.1"),
        ] {
            let Some(Decision::Computed(e)) = table_decision(&format!("{t} {q}")) else {
                panic!("{q}")
            };
            assert_eq!(e.value, v);
        }
        for q in [
            "Copy Total and Average for CY2032.",
            "Copy Average for 2032.",
            "Do not copy Total for FY2032.",
            "Copy North and South for CY2032.",
        ] {
            assert!(html_copy(&format!("{t} {q}")).is_none(), "{q}");
        }
        assert_eq!(
            column_copy("Total: 3 | Total charges: 4. Copy Total charges exactly.")
                .unwrap()
                .value,
            "4"
        );
        assert!(
            column_copy("Total: 3 | Total charges: 4. Copy Total and Total charges.").is_none()
        );
        for (name, q) in [
            ("平均値", "平均値を転記。"),
            ("合計", "合計の値を転記。"),
            ("平均数", "请抄录平均数。"),
            ("总计", "请抄录总计。"),
        ] {
            assert_eq!(
                column_copy(&format!("{name}: −3.00 | x: 6。{q}"))
                    .unwrap()
                    .value,
                "−3.00"
            );
        }
    }

    #[test]
    fn fiscal_calendar_and_ranges_require_one_explicit_period() {
        for (q, v) in [
            ("Copy Blue in fiscal year 2031. Do not calculate.", "−1.50"),
            ("Blueの2031暦年を計算せずに転記。", "+2.50"),
            ("请照录Red在2031/32财年的数值。", "0.01"),
            ("Copy Red in CY2031.", "1,200"),
            ("Blueの2031年度を転記。", "−1.50"),
            ("请原样抄写Blue在2031自然年的值。", "+2.50"),
        ] {
            assert_eq!(html_copy(&format!("{MIXED} {q}")).unwrap().value, v, "{q}");
        }
        for q in [
            "Copy Blue for 2031.",
            "Copy Blue for full year 2031.",
            "Copy Blue for FY 2031 and CY 2031.",
            "Blueの2031年通年を転記。",
            "Blueの2031年度4月から6月を転記。",
            "请原样抄写Red在2031/33财年的值。",
            "Copy Blue and Red in CY2031.",
            "Copy Red in fiscal year 2032.",
        ] {
            assert!(
                matches!(
                    table_decision(&format!("{MIXED} {q}")),
                    Some(Decision::Ambiguous)
                ),
                "{q}"
            );
        }
        let fiscal = FLAT.replace("2030", "FY 2030");
        assert_eq!(
            html_copy(&format!("{fiscal} Copy West for fiscal year 2030 Q2."))
                .unwrap()
                .value,
            "+0.30"
        );
        assert!(html_copy(&format!(
            "{fiscal} Copy West for April through June FY 2030."
        ))
        .is_none());
    }

    #[test]
    fn decimal_arithmetic_is_explicit_and_never_a_literal_copy() {
        for (q, v) in [
            ("Double Blue in FY 2031.", "-3"),
            ("Redの2031/32年度の半分を計算して。", "0.005"),
            ("计算2031财年Blue和Red之和。", "1.5"),
            (
                "What is the absolute difference between Blue and Red for CY2031?",
                "1197.5",
            ),
            ("Redの2031暦年の2倍を教えて。", "2400"),
        ] {
            let Some(Decision::Computed(e)) = table_decision(&format!("{MIXED} {q}")) else {
                panic!("{q}")
            };
            assert_eq!(e.value, v);
        }
        for q in [
            "Do not calculate double Blue in FY 2031.",
            "Copy Blue in FY 2031 then round it.",
            "Blueの2031年度の半分を計算しないで。",
            "不要计算2031财年Blue和Red之和。",
        ] {
            assert!(table_decision(&format!("{MIXED} {q}")).is_none(), "{q}");
        }
    }

    #[test]
    fn resolve_period_before_selecting_a_literal() {
        for (q, value) in [
            ("Read back West for January through March 2030.", "−0.20"),
            ("Westの2030年6月に終わる四半期を抜き出して。", "+0.30"),
            ("请照录West在2030年全年一栏的数字。", "0.1"),
            ("Quote West one quarter after 2029 Q4.", "−0.20"),
            ("Eastの2030年の最初の3か月を転記。", "2"),
            ("请照录West在2030年第一季度的下一季度。", "+0.30"),
            ("Copy West one quarter before 2030 Q2.", "−0.20"),
        ] {
            assert_eq!(
                html_copy(&format!("{FLAT} {q}")).unwrap().value,
                value,
                "{q}"
            );
        }
        for q in [
            "Copy West for 2030.",
            "Copy West Q2.",
            "Copy West 2030 Q2 and Q1.",
            "Quote West for fiscal 2030 Q1.",
            "Copy West for 2030 Q1 and 2031 Q1.",
            "Westの2030年通年と第1四半期を転記。",
            "Westの2030年2月から4月を転記。",
            "请照录West和East在2030年第一季度的值。",
            "请照录West在2030年7至9月的值。",
            "Copy West 2030 Q1 YoY.",
            "Copy West Q1 2030 and double it.",
        ] {
            assert_eq!(html_copy(&format!("{FLAT} {q}")), None, "{q}");
        }
        for source in [
            FLAT.replace("2030 Q2", "2030 Q1"),
            FLAT.replace("East", "West"),
            FLAT.replace("<td>2", "<td colspan='2'>2"),
            FLAT.replace("2030 Q2", "total"),
        ] {
            assert_eq!(html_copy(&format!("{source} Copy West 2030 Q1.")), None);
        }
    }

    #[test]
    fn comparison_is_not_a_calendar_period() {
        for (q, value) in [
            ("Quote East against the preceding three months.", "−1.0"),
            ("Westの一年前の同じ四半期の値を抜き出して。", "-3.0"),
            ("请摘录West与上个季度相比的读数。", "+3.20"),
        ] {
            assert_eq!(html_copy(&format!("{TABLE} {q}")).unwrap().value, value);
        }
        assert!(html_copy(&format!(
            "{TABLE} Copy East YoY against the preceding three months."
        ))
        .is_none());
    }

    #[test]
    fn distinguish_copy_destination_from_transform() {
        for q in [
            "表計算に東の値を見たまま転記。",
            "東を抜き出して。数字以外は不要。",
        ] {
            assert_eq!(
                column_copy(&format!("東: +1.00 | 西: 2。{q}"))
                    .unwrap()
                    .value,
                "+1.00"
            );
        }
        for q in [
            "表計算で東の値を再計算して転記。",
            "東以外を抜き出して。",
            "東を転記しない。",
        ] {
            assert!(column_copy(&format!("東: +1.00 | 西: 2。{q}")).is_none());
        }
    }

    #[test]
    fn matches_both_axes_excluding_footer() {
        for (q, v) in [
            ("Copy East, previous quarter.", "−1.0"),
            ("Westの前四半期比を転記。", "+3.20"),
            ("请原样抄写West同比数据。", "-3.0"),
        ] {
            assert_eq!(
                html_copy(&format!("{TABLE}\n{q}")).map(|e| e.hint()),
                Some(format!("Copy exactly: {v}"))
            );
        }
        for q in [
            "Copy West.",
            "Copy previous quarter.",
            "Copy West and East YoY.",
            "Copy West QoQ or YoY.",
            "Copy West QoQ plus 2.",
            "Westの前年同期比を転記しないで。",
            "请抄写West同比再加一。",
        ] {
            assert_eq!(html_copy(&format!("{TABLE}\n{q}")), None, "{q}");
        }
        for t in [
            TABLE.replace("West", "East"),
            TABLE.replace("Same quarter of the previous year", "Previous quarter"),
            TABLE.replace("<td>0.0", "<td rowspan='2'>0.0"),
            TABLE.replace("<td>0.0</td>", ""),
            TABLE.replace("0.0", "<table></table>"),
            TABLE.repeat(2),
        ] {
            assert_eq!(
                html_copy(&format!("{t} Copy East, previous quarter.")),
                None
            );
        }
    }
    #[test]
    fn label_boundaries_and_alternative_instructions() {
        for q in [
            "A1: 4 | A12: +1.0. Transcribe A12 unchanged.",
            "A1: 4 | A12: +1.0。A12の原文を転記。",
            "A1: 4 | A12: +1.0。照抄A12。",
        ] {
            assert_eq!(
                column_copy(q).map(|e| e.hint()).as_deref(),
                Some("Copy exactly: +1.0")
            );
        }
        for q in [
            "A1: 4 | A12: +1.0. Transcribe A123 unchanged.",
            "X: +3 | Y: 1. Copy X and multiply by two.",
            "東: +1 | 西: -1。東を符号なしで転記。",
            "甲: 2 | 乙: 3。请抄写甲和乙。",
        ] {
            assert_eq!(column_copy(q), None);
        }
    }
}
