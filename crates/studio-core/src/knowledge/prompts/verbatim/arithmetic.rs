//! Small, explicit operations on cells in the same period. No expression
//! evaluator, rounding, or binary floating point.
use super::{literal, mentions, transcription, Evidence};

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Operation {
    Copy,
    Double,
    Half,
    Sum,
    Mean,
    Gap,
}

impl Operation {
    pub(super) fn parse(request: &str) -> Option<(Self, String)> {
        let mut rest = request.to_owned();
        for phrase in [
            "do not calculate",
            "without calculating",
            "no calculation",
            "計算せずに",
            "計算せず",
            "計算不要",
            "无需计算",
            "不要计算",
        ] {
            rest = rest.replace(phrase, " ");
        }
        let forbids_math = rest != request;
        let mut found = None;
        for (op, terms) in [
            (
                Self::Double,
                &[
                    "double",
                    "twice",
                    "multiply by two",
                    "multiply by 2",
                    "2倍",
                    "二倍",
                    "两倍",
                    "翻倍",
                    "乘以2",
                ][..],
            ),
            (
                Self::Half,
                &[
                    "half of",
                    "halve",
                    "divide by two",
                    "divide by 2",
                    "半分",
                    "2で割った",
                    "一半",
                    "除以2",
                ][..],
            ),
            (
                Self::Sum,
                &[
                    "sum of", "sum", "total of", "total", "合計", "总和", "求和", "之和", "合计",
                    "总计",
                ][..],
            ),
            (
                Self::Mean,
                &[
                    "average of",
                    "average",
                    "mean of",
                    "mean",
                    "平均値",
                    "平均值",
                    "平均数",
                    "平均",
                ][..],
            ),
            (
                Self::Gap,
                &[
                    "absolute difference",
                    "absolute gap",
                    "差の絶対値",
                    "差的绝对值",
                ][..],
            ),
        ] {
            for term in terms {
                if mentions(&rest, term) {
                    if found.replace(op).is_some() || rest.matches(term).count() != 1 {
                        return None;
                    }
                    rest = rest.replacen(term, " ", 1);
                }
            }
        }
        if let Some(op) = found {
            if forbids_math
                || ["not", "never", "不要", "ではなく", "しない", "不要把"]
                    .iter()
                    .any(|s| mentions(request, s))
            {
                return None;
            }
            // A second requested output or an excluded operation must not
            // turn into a copy request for the first cell.
            for term in ["calculate", "compute", "計算して", "計算", "计算"] {
                rest = rest.replace(term, " ");
            }
            if !transcription(&format!("copy {rest}")) {
                return None;
            }
            Some((op, rest))
        } else {
            transcription(&rest).then_some((Self::Copy, rest))
        }
    }

    pub(super) fn resolve(self, mut cells: Vec<Evidence>) -> Option<Evidence> {
        let binary = matches!(self, Self::Sum | Self::Gap | Self::Mean);
        if cells.len() != if binary { 2 } else { 1 } {
            return None;
        }
        let first = cells.remove(0);
        if self == Self::Copy {
            return Some(first);
        }
        let (a, places) = decimal(&first.value)?;
        let (b, other) = if binary {
            decimal(&cells[0].value)?
        } else {
            (2, 0)
        };
        let scale = places.max(other);
        let x = a.checked_mul(10i128.pow(scale - places))?;
        let y = b.checked_mul(10i128.pow(scale - other))?;
        let (n, scale, op) = match self {
            Self::Double => (x.checked_mul(2)?, scale, "×"),
            Self::Half => (x.checked_mul(5)?, scale + 1, "÷"),
            Self::Sum => (x.checked_add(y)?, scale, "+"),
            Self::Mean => (x.checked_add(y)?.checked_mul(5)?, scale + 1, "mean of"),
            Self::Gap => (x.checked_sub(y)?.checked_abs()?, scale, "absolute gap"),
            Self::Copy => unreachable!(),
        };
        let rhs = if binary {
            format!("{} ({})", cells[0].address, cells[0].value)
        } else {
            "2".into()
        };
        let address = format!("{} ({}) {op} {rhs}", first.address, first.value);
        let value = render(n, scale);
        literal(&value).then_some(Evidence { address, value })
    }
}

fn decimal(value: &str) -> Option<(i128, u32)> {
    let raw = value.replace(',', "").replace('−', "-");
    if !literal(&raw) {
        return None;
    }
    let scale = raw.split_once('.').map_or(0, |(_, f)| f.len()) as u32;
    Some((raw.replace('.', "").parse().ok()?, scale))
}

fn render(n: i128, scale: u32) -> String {
    if scale == 0 {
        return n.to_string();
    }
    let mut out = format!("{:0width$}", n.unsigned_abs(), width = scale as usize + 1);
    out.insert(out.len() - scale as usize, '.');
    if n < 0 {
        out.insert(0, '-');
    }
    out.trim_end_matches('0').trim_end_matches('.').to_string()
}
