//! A development failure must leave the final questions unanswered.
//! Keep protocol decisions and retention on the same scoring rule.
use super::{score, Case, Comparison, Draft};

pub(super) fn passed(row: &Comparison, case: &Case) -> bool {
    row.baseline.is_some()
        && row
            .candidate
            .as_ref()
            .is_some_and(|a| a.passed && score(case, &a.text, a.truncated))
        && (case.kind != "locality"
            || row
                .baseline
                .as_ref()
                .is_some_and(|a| a.passed && score(case, &a.text, a.truncated)))
}

#[derive(PartialEq)]
enum Stage {
    Development,
    Final,
    Skipped,
}

pub(super) struct Gate<'a> {
    draft: &'a Draft,
    stage: Stage,
    answers: Vec<Comparison>,
}

impl<'a> Gate<'a> {
    pub fn new(draft: &'a Draft) -> Self {
        Self {
            draft,
            stage: if draft.has_development() {
                Stage::Development
            } else {
                Stage::Final
            },
            answers: vec![Comparison::default(); draft.evaluation.len()],
        }
    }

    pub fn record(
        &mut self,
        index: usize,
        phase: &str,
        answer: super::Answer,
    ) -> Result<&Comparison, &'static str> {
        let case = self
            .draft
            .evaluation
            .get(index)
            .ok_or("Invalid answer index")?;
        if self.stage == Stage::Skipped || case.development != (self.stage == Stage::Development) {
            return Err("Answer outside authorized evaluation split");
        }
        let row = &mut self.answers[index];
        let slot = match phase {
            "baseline" => &mut row.baseline,
            "candidate" => &mut row.candidate,
            _ => return Err("Invalid answer phase"),
        };
        if slot.is_some() {
            return Err("Duplicate evaluation answer");
        }
        *slot = Some(answer);
        Ok(row)
    }

    fn complete(&self, development: bool) -> bool {
        self.answers
            .iter()
            .zip(&self.draft.evaluation)
            .filter(|(_, case)| case.development == development)
            .all(|(row, _)| row.baseline.is_some() && row.candidate.is_some())
    }

    pub fn decide(&mut self) -> Result<&'static [u8], &'static str> {
        if self.stage != Stage::Development || !self.complete(true) {
            return Err("Unexpected or incomplete development review");
        }
        if self
            .answers
            .iter()
            .zip(&self.draft.evaluation)
            .all(|(row, case)| !case.development || passed(row, case))
        {
            self.stage = Stage::Final;
            Ok(b"final\n")
        } else {
            self.stage = Stage::Skipped;
            Ok(b"skip\n")
        }
    }

    pub fn finish(&self) -> Result<&'static str, &'static str> {
        match self.stage {
            Stage::Skipped => Ok("skipped"),
            Stage::Final if self.complete(false) => Ok("completed"),
            _ => Err("Missing evaluation results"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::knowledge::{tests::draft, Answer};

    fn split() -> Draft {
        let mut d = draft();
        d.training[0].family = "source".into();
        for row in &mut d.evaluation {
            row.family = format!("Final {}", row.kind);
        }
        for i in [0, 3] {
            let mut case = d.evaluation[i].clone();
            case.development = true;
            case.prompt = format!("Development {}", case.kind);
            case.family = format!("Dev {}", case.kind);
            d.evaluation.push(case);
        }
        d
    }

    fn answer(text: &str) -> Answer {
        Answer {
            passed: true,
            text: text.into(),
            truncated: false,
            tokens: 1,
            elapsed_ms: 1,
            reasons: vec![],
        }
    }

    #[test]
    fn development_cannot_supply_final_coverage_or_share_families() {
        let mut d = split();
        assert!(d.validate(true).is_ok());
        d.evaluation[4].family = "  FINAL　target ".into();
        assert_eq!(d.validate(true).unwrap_err(), "splitOverlap");
        let issue = d.family_issue().unwrap();
        assert_eq!((issue.evaluation, issue.row), (Some(1), 5));
        let mut d = split();
        d.evaluation[1].development = true;
        assert_eq!(d.validate(true).unwrap_err(), "finalCoverage");
        d.evaluation.pop();
        assert_eq!(d.validate(true).unwrap_err(), "developmentCoverage");
        d.training[0].family.clear();
        for c in &mut d.evaluation {
            c.family.clear();
        }
        assert_eq!(d.validate(true).unwrap_err(), "familyMissing");
    }

    #[test]
    fn final_answers_require_complete_and_passing_development_pairs() {
        let d = split();
        let mut gate = Gate::new(&d);
        assert!(gate.record(0, "baseline", answer("answer")).is_err());
        assert!(gate.finish().is_err());
        assert!(gate.decide().is_err());
        for index in [4, 5] {
            gate.record(index, "baseline", answer("answer")).unwrap();
            assert!(gate.record(index, "baseline", answer("answer")).is_err());
            gate.record(index, "candidate", answer("answer")).unwrap();
        }
        assert_eq!(gate.decide().unwrap(), b"final\n");
        assert!(gate.decide().is_err());
        assert!(gate.finish().is_err());
        for index in 0..4 {
            gate.record(index, "candidate", answer("answer")).unwrap();
            gate.record(index, "baseline", answer("answer")).unwrap();
        }
        assert_eq!(gate.finish(), Ok("completed"));
    }

    #[test]
    fn bad_locality_or_wrong_candidate_closes_final_despite_forged_pass_flags() {
        let d = split();
        for (bad, arm) in [(4, "candidate"), (5, "baseline"), (5, "candidate")] {
            let mut gate = Gate::new(&d);
            for index in [4, 5] {
                for phase in ["baseline", "candidate"] {
                    let text = if index == bad && phase == arm {
                        "wrong"
                    } else {
                        "answer"
                    };
                    gate.record(index, phase, answer(text)).unwrap();
                }
            }
            assert_eq!(gate.decide().unwrap(), b"skip\n");
            assert!(gate.record(0, "candidate", answer("answer")).is_err());
            assert!(gate.decide().is_err());
            assert_eq!(gate.finish(), Ok("skipped"));
        }
    }
}
