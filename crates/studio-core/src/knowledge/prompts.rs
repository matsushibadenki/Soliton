//! Input-only annotations for short Gemma numeric edits. No expected answers,
//! evaluation roles, split flags or language labels enter the transformation.
use super::Draft;
use serde_json::{json, Value};

fn identifiers(prompt: &str) -> impl Iterator<Item = &str> {
    prompt
        .split(|c: char| !(c.is_ascii_alphanumeric() || "_-".contains(c)))
        .filter(|word| {
            let letters = word.bytes().take_while(u8::is_ascii_uppercase).count();
            (1..=8).contains(&letters)
                && (1..=8).contains(&(word.len() - letters))
                && word[letters..].bytes().all(|c| c.is_ascii_digit())
        })
}

fn identifier(prompt: &str) -> Option<&str> {
    let mut ids = identifiers(prompt);
    let first = ids.next()?;
    ids.all(|id| id == first).then_some(first)
}

// A constant number across several translations can be memorized as the
// default response. Give it a shared, explicit key when the records agree.
fn record_key(d: &Draft) -> Option<&str> {
    let first = d.training.first()?;
    if d.training.len() < 2
        || first.response.is_empty()
        || !first.response.bytes().all(|c| c.is_ascii_digit())
        || d.training.iter().any(|r| r.response != first.response)
    {
        return None;
    }
    let id = identifier(&first.prompt)?;
    d.training
        .iter()
        .skip(1)
        .all(|r| identifier(&r.prompt) == Some(id))
        .then_some(id)
}

// Self-contained copying exercises unrelated to any experiment or test label.
// Each number is present in the corresponding input. They are never model facts.
const COPY_ROWS: [(&str, &str); 6] = [
    ("An unrelated card shows 17. Copy the number only.", "17"),
    ("別のラベルには29と書かれています。数字だけ答えて。", "29"),
    ("另一张表格中的数字是41。只写数字。", "41"),
    (
        "Value on a separate form: 306. Give only the digits.",
        "306",
    ),
    (
        "伝票の記載値は582です。記載値を数字のみで答えてください。",
        "582",
    ),
    ("读出这条记录中的数值：914。只回答数字。", "914"),
];

pub(super) fn uses_mixture(d: &Draft) -> bool {
    d.operation == "add"
        && (d.auto_recipe || (d.layers == 2 && d.steps == 30 && d.learning_rate == 0.0001))
        && d.training.len() <= 6
        && record_key(d).is_some()
        && COPY_ROWS.iter().all(|(_, a)| d.training[0].response != *a)
}

pub(super) fn copy_overlap(d: &Draft) -> bool {
    uses_mixture(d)
        && d.evaluation.iter().any(|r| {
            let prompt = super::normalized(&r.prompt);
            COPY_ROWS
                .iter()
                .any(|(q, _)| prompt == super::normalized(q))
        })
}

pub(super) fn mixture(d: &Draft) -> Option<Value> {
    uses_mixture(d).then(|| json!({
        "version": "numeric-copy-v1",
        "every": 10,
        "training": COPY_ROWS.map(|(prompt,response)| json!({"prompt":prompt,"response":response})),
    }))
}

// Keep calendar months separate from fixed time. In particular, no
// interpretation is supplied for days in a month/year or compound conditions.
fn unit(s: &str) -> Option<(&'static str, &'static str)> {
    Some(match s {
        "年" | "年間" => ("calendar", "year"),
        "か月" | "カ月" | "ヶ月" | "箇月" | "个月" => ("calendar", "month"),
        "週" | "週間" | "周" | "星期" => ("time", "week"),
        "日" | "日間" | "天" => ("time", "day"),
        "時間" | "小时" | "个小时" => ("time", "hour"),
        "分" | "分間" | "分钟" => ("time", "minute"),
        "秒" | "秒間" | "秒钟" => ("time", "second"),
        "キロメートル" | "千米" | "公里" => ("length", "kilometer"),
        "メートル" | "米" => ("length", "meter"),
        "センチ" | "センチメートル" | "厘米" => ("length", "centimeter"),
        "ミリメートル" | "毫米" => ("length", "millimeter"),
        "キログラム" | "公斤" | "千克" => ("mass", "kilogram"),
        "グラム" | "克" => ("mass", "gram"),
        "ミリグラム" | "毫克" => ("mass", "milligram"),
        "リットル" | "升" => ("volume", "liter"),
        "ミリリットル" | "毫升" => ("volume", "milliliter"),
        _ => return None,
    })
}

fn quantity(s: &str) -> Option<(u32, &str)> {
    let first = s.chars().next()?;
    if let Some(n) = "一二三四五六七八九十".chars().position(|c| c == first) {
        return Some((1 + n as u32, &s[first.len_utf8()..]));
    }
    if let Some(rest) = s.strip_prefix('两') {
        return Some((2, rest));
    }
    let len = s.bytes().take_while(u8::is_ascii_digit).count();
    if len > 4 || s.starts_with('0') {
        return None;
    }
    Some((s[..len].parse().ok()?, &s[len..]))
}

fn conversion(prompt: &str) -> Option<String> {
    let compact: String = prompt
        .trim()
        .chars()
        .map(|c| match c {
            '０'..='９' => char::from_u32(c as u32 - '０' as u32 + '0' as u32).unwrap(),
            _ => c,
        })
        .collect();
    let (question, instruction) = compact
        .trim_end_matches(['。', '.'])
        .split_once(['？', '?', '。'])?;
    let (n, rest) = quantity(question)?;
    let (src, dst) = match instruction.trim() {
        "数字のみ"
        | "数字だけ"
        | "数字だけ答えて"
        | "数字だけで答えてください"
        | "数字のみで答えてください" => rest
            .strip_suffix("ですか")
            .unwrap_or(rest)
            .split_once("は何")?,
        "只写数字" | "只回答数字" | "只用数字回答" | "仅写数字" => {
            ["有多少", "有几", "等于多少", "等于几", "是多少"]
                .iter()
                .find_map(|sep| rest.split_once(sep))?
        }
        _ => return None,
    };
    let (a, source) = unit(src)?;
    let (b, target) = unit(dst)?;
    if a != b || source == target {
        return None;
    }
    let amount = match n {
        1 => format!("one {source}"),
        2 => format!("two {source}s"),
        _ => format!("{n} {source}s"),
    };
    Some(format!("How many {target}s are in {amount}? Digits only."))
}

// For a short statement followed by a numeric lookup, surface every supplied
// integer in source order. The model still has to select and generate the
// value. Do not break decimals, signed values, dates or IDs into candidates.
fn readback(prompt: &str) -> Option<String> {
    if prompt.len() > 512 || prompt.contains(['\r', '\n']) {
        return None;
    }
    let (source, request) = prompt.trim().split_once(['。', '.'])?;
    if source.len() > 240
        || source.contains(['?', '？', '何', '−', '+', '-', '/', ',', '，', '～', '〜'])
        // A later amount or a reference to another ID makes a first-clause
        // readback unsafe. Preserve the original question in that case.
        || request.split(|c: char| !c.is_ascii_alphanumeric())
            .any(|word| word.as_bytes().first().is_some_and(u8::is_ascii_digit))
        || identifiers(request).any(|id| !identifiers(source).any(|known| known == id))
    {
        return None;
    }
    // A question followed solely by a formatting instruction (e.g. an
    // arithmetic exercise) is not a statement followed by a lookup.
    if [
        "たす",
        "足す",
        "ひく",
        "かける",
        "割る",
        "いくつ",
        "ですか",
        "等于几",
        "加上",
    ]
    .iter()
    .any(|s| source.contains(s))
    {
        return None;
    }
    let request = request
        .trim()
        .trim_end_matches(['.', '。'])
        .to_ascii_lowercase();
    if ![
        "digits only",
        "number only",
        "as digits",
        "数字のみ",
        "数字だけ",
        "数字だけで答えて",
        "数字のみで答えてください",
        "只写数字",
        "只回答数字",
        "仅回答数字",
    ]
    .iter()
    .any(|s| request.len() > s.len() && request.ends_with(s))
        || [
            "convert",
            "sum",
            "total",
            "minus",
            "plus",
            "difference",
            "combined",
            "換算",
            "合計",
            "差は",
            "残り",
            "合わせ",
            "总共",
            "合计",
            "相差",
            "还剩",
            "换算",
        ]
        .iter()
        .any(|s| request.contains(s))
    {
        return None;
    }
    let mut values = Vec::new();
    for word in source.split(|c: char| !c.is_ascii_alphanumeric()) {
        let n = word.bytes().take_while(u8::is_ascii_digit).count();
        if n == 0 {
            continue;
        }
        if n > 9
            || !matches!(
                &word[n..],
                "" | "mm" | "cm" | "m" | "km" | "g" | "kg" | "ml" | "L" | "min" | "h"
            )
        {
            return None;
        }
        values.push(&word[..n]);
    }
    if !(1..=4).contains(&values.len()) {
        return None;
    }
    Some(format!(
        "Input numbers: {}\nCopy the requested value from the input.",
        values.join(", ")
    ))
}

pub(super) fn annotations(d: &Draft) -> Option<Value> {
    if d.operation != "add" {
        return None;
    }
    let key = record_key(d);
    let mixed = uses_mixture(d);
    let cue = if mixed { "\nStored numeric value:" } else { "" };
    let suffix = |prompt: &str| {
        if let Some(id) = key.filter(|id| identifier(prompt) == Some(*id)) {
            return Some(format!("Record ID: {id}{cue}"));
        }
        conversion(prompt).or_else(|| if mixed { readback(prompt) } else { None })
    };
    let train: Vec<_> = d.training.iter().map(|r| suffix(&r.prompt)).collect();
    let eval: Vec<_> = d.evaluation.iter().map(|r| suffix(&r.prompt)).collect();
    train.iter().chain(&eval).any(Option::is_some).then(|| {
        json!({
            "version": "numeric-context-v1", "recordKey": key, "training": train, "evaluation": eval
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::knowledge::Example;

    #[test]
    fn conversion_asks_for_the_target_without_supplying_a_factor() {
        for (question, expected) in [
            (
                "３週間は何日ですか。数字のみ。",
                "How many days are in 3 weeks? Digits only.",
            ),
            (
                "一年有几个月？只写数字。",
                "How many months are in one year? Digits only.",
            ),
            (
                "1年は何か月ですか。数字だけ答えて。",
                "How many months are in one year? Digits only.",
            ),
            (
                "两公斤等于多少克？只回答数字。",
                "How many grams are in two kilograms? Digits only.",
            ),
            (
                "十秒は何分？数字だけ",
                "How many minutes are in 10 seconds? Digits only.",
            ),
        ] {
            assert_eq!(conversion(question).as_deref(), Some(expected));
        }
    }

    #[test]
    fn no_inference_for_ambiguous_units_negation_or_conditions() {
        for prompt in [
            "一年有多少天？只写数字。",
            "1ヶ月は何日ですか。数字のみ。",
            "一米有几秒？只写数字。",
            "1年は何か月ですか。数字のみ。休日を除く。",
            "1年は何か月ですか。数字だけで答えないで。",
            "2月は何日ですか。数字のみ。",
            "1.5時間は何分ですか。数字のみ。",
            "A1の1時間は何分ですか。数字のみ。",
            "一年有几个月？请解释。",
            "一升有多少克？只写数字。",
        ] {
            assert_eq!(conversion(prompt), None, "{prompt}");
        }
    }

    fn records() -> Draft {
        let mut d = Draft {
            training: ["Capacity of RX4?", "RX4の容量は？", "RX4容量？"]
                .map(|prompt| Example {
                    prompt: prompt.into(),
                    response: "79".into(),
                    ..Default::default()
                })
                .into(),
            ..Draft::default()
        };
        for (r, p) in d
            .evaluation
            .iter_mut()
            .zip(["RX4は？", "RX40", "XRX4", "RX4-B"])
        {
            r.prompt = p.into();
        }
        d
    }

    #[test]
    fn context_is_keyed_only_to_exact_ids_and_independent_of_rules() {
        assert_eq!(identifier("RX4 or AB8?"), None);
        assert_eq!(identifier("RX4 or RX4?"), Some("RX4"));
        let mut d = records();
        let plan = annotations(&d).unwrap();
        assert_eq!(
            plan["training"],
            json!(["Record ID: RX4", "Record ID: RX4", "Record ID: RX4"])
        );
        assert_eq!(
            plan["evaluation"],
            json!(["Record ID: RX4", null, null, null])
        );
        for r in &mut d.evaluation {
            r.expected = "whatever".into();
            r.kind = "locality".into();
            r.development = true;
            r.language = "en".into();
        }
        assert_eq!(annotations(&d), Some(plan));
        d.operation = "suppress".into();
        assert!(annotations(&d).is_none());
    }

    #[test]
    fn copy_exercises_are_disjoint_and_do_not_follow_evaluation_labels() {
        let mut d = records();
        assert!(!uses_mixture(&d));
        d.layers = 2;
        d.steps = 30;
        let m = mixture(&d).unwrap();
        assert_eq!(m["every"], 10);
        let context = annotations(&d).unwrap();
        assert_eq!(
            context["training"][0],
            "Record ID: RX4\nStored numeric value:"
        );
        assert_eq!(context["training"][0], context["evaluation"][0]);
        assert_eq!(context["evaluation"][1], Value::Null);
        let rows = m["training"].as_array().unwrap();
        assert_eq!(rows.len(), 6);
        for row in rows {
            assert!(row["prompt"]
                .as_str()
                .unwrap()
                .contains(row["response"].as_str().unwrap()));
            assert_ne!(row["response"], "79");
        }
        d.evaluation[0].expected = "different".into();
        d.evaluation[0].kind = "locality".into();
        assert_eq!(mixture(&d), Some(m));
        assert!(!copy_overlap(&d));
        d.evaluation[1].prompt = format!("  {}   ", COPY_ROWS[0].0.to_uppercase());
        assert!(copy_overlap(&d));
        d.operation = "suppress".into();
        assert!(!uses_mixture(&d));
        d.operation = "add".into();
        d.training[0].response = "42".into();
        assert!(!uses_mixture(&d));
    }

    #[test]
    fn readback_keeps_all_candidates_and_excludes_record_ids() {
        for (q, expected) in [
            ("K6 weighs 18 g. Give the weight as digits.", "18"),
            ("別の部品は3袋で42個です。個数を数字だけで答えて。", "3, 42"),
            ("另一条记录中有56箱。共有几箱？只写数字。", "56"),
            ("ZX22の長さは56mmです。長さは何mmですか。数字のみ。", "56"),
        ] {
            assert_eq!(
                readback(q),
                Some(format!(
                    "Input numbers: {expected}\nCopy the requested value from the input."
                ))
            );
        }
        for q in [
            "7たす8はいくつですか。数字のみ。",
            "2かける3。数字だけで答えてください。",
            "What is 3 plus 4. Digits only.",
            "2加3等于几。只写数字。",
            "K9 is another item. Number only.",
            "K9 carries 25 kg. What is the weight of K91? Number only.",
            "K9 is 25 kg. K91 is 33 kg. Give the second weight. Digits only.",
            "2 hours? Digits only.",
            "1年は何か月ですか。数字だけ答えて。",
            "1分钟有几秒？只写数字。",
            "11.5 kg are listed. Digits only.",
            "12 items. Explain the count.",
            "There are 2 and 5. Give the sum. Digits only.",
            "The reading was -35. Number only.",
            "貨物は3箱です。数字だけで答えないで。",
            "One box has 1,024 items. Number only.",
        ] {
            assert_eq!(readback(q), None, "{q}");
        }
    }

    #[test]
    fn skip_ambiguous_or_non_numeric_training() {
        let mut d = records();
        d.training[0].response = "67".into();
        assert!(annotations(&d).is_none());
        for row in &mut d.training {
            row.response = "red".into();
        }
        assert!(annotations(&d).is_none());
        for row in &mut d.training {
            row.response = "79".into();
            row.prompt.push_str(" AB8");
        }
        assert!(annotations(&d).is_none());
    }
}
