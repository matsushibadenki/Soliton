//! Input-only extraction for literal transcriptions. Ambiguity disables both
//! the copy hint and the sign constraint. No question metadata enters here.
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
    let any = |terms: &[&str]| terms.iter().any(|s| mentions(request, s));
    !any(&[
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

pub(super) fn column_copy(prompt: &str) -> Option<String> {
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
    Some(format!(
        "Copy exactly: {}",
        values[column(&labels, &request)?]
    ))
}

// Only complete, flat, XML-compatible tables with a single column-header
// row and an explicit stub column. Never interpret arbitrary page markup.
fn cells(row: Node<'_, '_>, header: bool) -> Option<Vec<String>> {
    if !row.has_tag_name("tr") {
        return None;
    }
    let mut out = Vec::new();
    for cell in row.children().filter(Node::is_element) {
        let tag = if header { "th" } else { "td" };
        if !(cell.has_tag_name(tag) || (!header && out.is_empty() && cell.has_tag_name("th")))
            || cell.has_attribute("rowspan")
            || cell.has_attribute("colspan")
            || cell.children().any(|n| !n.is_text())
        {
            return None;
        }
        out.push(cell.text().unwrap_or("").trim().to_string());
    }
    Some(out)
}

fn period(label: &str, request: &str) -> bool {
    if mentions(request, label) {
        return true;
    }
    let terms: &[&str] = match label {
        "previous quarter" | "quarter on quarter" | "quarter-on-quarter" => {
            &["qoq", "quarter-on-quarter", "前期比", "前四半期比", "环比"]
        }
        "same quarter of the previous year" | "year on year" | "year-on-year" => {
            &["yoy", "year-on-year", "前年同期比", "同比"]
        }
        _ => &[],
    };
    terms.iter().any(|s| mentions(request, s))
}

pub(super) fn html_copy(prompt: &str) -> Option<String> {
    if prompt.len() > 4096 {
        return None;
    }
    let (source, request) = prompt.trim().split_once("</table>")?;
    let request = normalized(request);
    if !transcription(&request) {
        return None;
    }
    let html = format!("{source}</table>")
        .replace("&nbsp;", "&#160;")
        .replace("&minus;", "&#8722;");
    let doc = Document::parse(&html).ok()?;
    let table = doc.root_element();
    if !table.has_tag_name("table")
        || table.descendants().skip(1).any(|n| {
            n.has_tag_name("table") || n.has_tag_name("script") || n.has_attribute("hidden")
        })
    {
        return None;
    }
    let (mut head, mut body) = (None, None);
    for group in table.children().filter(Node::is_element) {
        match group.tag_name().name() {
            "thead" if head.is_none() => head = Some(group),
            "tbody" if body.is_none() => body = Some(group),
            "tfoot" | "caption" => (),
            _ => return None,
        }
    }
    let mut rows = head?.children().filter(Node::is_element);
    let header = cells(rows.next()?, true)?;
    if rows.next().is_some() || header.len() < 3 {
        return None;
    }
    let labels = header[1..]
        .iter()
        .map(|s| normalized(s))
        .collect::<Vec<_>>();
    let col = column(&labels, &request)? + 1;
    let mut names = Vec::new();
    let mut values = Vec::new();
    for row in body?.children().filter(Node::is_element) {
        let fields = cells(row, false)?;
        if fields.len() != header.len()
            || fields[0].is_empty()
            || !fields[1..].iter().all(|v| literal(v))
        {
            return None;
        }
        names.push(normalized(&fields[0]));
        values.push(fields[col].clone());
    }
    let row = unique((0..names.len()).filter(|&i| period(&names[i], &request)))?;
    Some(format!("Copy exactly: {}", values[row]))
}

#[cfg(test)]
mod tests {
    use super::*;
    const TABLE: &str = r#"<table><caption>Survey</caption><thead><tr><th></th><th>West</th><th>East</th></tr></thead><tfoot><tr><td colspan="3">West +99.0</td></tr></tfoot><tbody><tr><th>Previous quarter</th><td>+3.20</td><td>&minus;1.0</td></tr><tr><td>Same quarter of the previous year</td><td>-3.0</td><td>0.0</td></tr></tbody></table>"#;
    #[test]
    fn matches_both_axes_excluding_footer() {
        for (q, v) in [
            ("Copy East, previous quarter.", "−1.0"),
            ("Westの前四半期比を転記。", "+3.20"),
            ("请原样抄写West同比数据。", "-3.0"),
        ] {
            assert_eq!(
                html_copy(&format!("{TABLE}\n{q}")),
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
            assert_eq!(column_copy(q).as_deref(), Some("Copy exactly: +1.0"));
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
