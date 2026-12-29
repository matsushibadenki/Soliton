//! Input-only extraction for literal transcriptions. Ambiguity disables both
//! the copy hint and the sign constraint. No question metadata enters here.
mod arithmetic;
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

fn mentions(request: &str, label: &str) -> bool {
    let word = |c: char| c.is_ascii_alphanumeric() || matches!(c, '_' | '-');
    !label.is_empty()
        && request.match_indices(label).any(|(i, _)| {
            !(label.starts_with(word) && request[..i].ends_with(word)
                || label.ends_with(word) && request[i + label.len()..].starts_with(word))
        })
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
    let col = unique((0..labels.len()).filter(|&i| mentions(request, &labels[i])))?;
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
    if !transcription(&request) {
        return None;
    }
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
        if !(cell.has_tag_name("td") || ((header || out.is_empty()) && cell.has_tag_name("th")))
            || ["rowspan", "colspan"]
                .iter()
                .any(|&k| cell.attribute(k).is_some_and(|v| v != "1"))
            || cell.descendants().skip(1).any(|n| {
                !n.is_text()
                    && !["strong", "span", "b", "em"]
                        .iter()
                        .any(|&tag| n.has_tag_name(tag))
            })
        {
            return None;
        }
        let text = cell
            .descendants()
            .filter(Node::is_text)
            .filter_map(|n| n.text())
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

fn select_period(axis: &[String], stub: &str, request: &str) -> Option<Option<usize>> {
    let parsed: Vec<_> = axis.iter().map(|s| Calendar::header(s, stub)).collect();
    if parsed.iter().all(Option::is_none) {
        return None;
    }
    if parsed.iter().any(Option::is_none) {
        return Some(None);
    }
    let mixed = parsed.iter().flatten().any(Calendar::fiscal)
        && parsed.iter().flatten().any(|p| !p.fiscal());
    let target = Calendar::request(request, mixed);
    Some(target.and_then(|t| unique((0..axis.len()).filter(|&i| parsed[i].as_ref() == Some(&t)))))
}

pub(super) fn table_decision(prompt: &str) -> Option<Decision> {
    if prompt.len() > 4096 {
        return None;
    }
    let (source, request) = prompt.trim().split_once("</table>")?;
    let (op, request) = Operation::parse(&normalized(request))?;
    let html = format!("{source}</table>")
        .replace("&nbsp;", "&#160;")
        .replace("&minus;", "&#8722;")
        .replace("&ndash;", "&#8211;");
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
    let (mut head, mut body) = (None, None);
    for group in table.children().filter(Node::is_element) {
        match group.tag_name().name() {
            "thead" if head.is_none() => head = Some(group),
            "tbody" if body.is_none() => body = Some(group),
            "tr" => flat.push(group),
            "colgroup" | "tfoot" | "caption" => (),
            _ => return None,
        }
    }
    let (first, rows) = match (head, body) {
        (Some(head), Some(body)) if flat.is_empty() => {
            let mut headers = head.children().filter(Node::is_element);
            let first = headers.next()?;
            if headers.next().is_some() {
                return None;
            }
            (
                first,
                body.children().filter(Node::is_element).collect::<Vec<_>>(),
            )
        }
        (None, Some(body)) if flat.is_empty() => {
            let mut rows = body.children().filter(Node::is_element);
            (rows.next()?, rows.collect())
        }
        (None, None) if flat.len() >= 2 => (flat.remove(0), flat),
        _ => return None,
    };
    let header = cells(first, true)?;
    if !(2..=17).contains(&header.len()) {
        return None;
    }
    let labels = header[1..]
        .iter()
        .map(|s| normalized(s))
        .collect::<Vec<_>>();

    let mut names = Vec::new();
    let mut values = Vec::new();
    for row in rows {
        let fields = cells(row, false)?;
        if fields.len() != header.len()
            || fields[0].is_empty()
            || !fields[1..]
                .iter()
                .all(|v| numeric_cell(v) || matches!(v.as_str(), "" | "—" | ".." | "N/A"))
        {
            return None;
        }
        names.push(normalized(&fields[0]));
        values.push(fields);
    }
    let stub = normalized(&header[0]);
    let cols = select_period(&labels, "", &request);
    let rows = select_period(&names, &stub, &request);
    let cell = |row: usize, col: usize| Evidence {
        address: format!("{} | {}", values[row][0], header[col + 1]),
        value: values[row][col + 1].clone(),
    };
    let (axis, period, transposed) = match (cols, rows) {
        (Some(p), None) => (&names, p, false),
        (None, Some(p)) => (&labels, p, true),
        (None, None) => {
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
    let Some(period) = period else {
        return Some(Decision::Ambiguous);
    };
    let mut matches = Vec::new();
    for (i, label) in axis.iter().enumerate() {
        if mentions(&request, label) {
            if axis[..i].contains(label) {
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
    }
    Some(match op.resolve(matches) {
        Some(e) if op == Operation::Copy => Decision::Literal(e),
        Some(e) => Decision::Computed(e),
        None => Decision::Ambiguous,
    })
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
