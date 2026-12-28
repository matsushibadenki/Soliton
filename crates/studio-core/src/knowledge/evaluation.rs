//! A development failure must leave the final questions unanswered.
//! Keep protocol decisions and retention on the same scoring rule.
use super::{score, Case, Comparison, Draft};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct Recipe {
    pub layers: u32,
    steps: u32,
    learning_rate: f64,
}

pub(super) const RECIPES: [Recipe; 2] = [
    Recipe {
        layers: 2,
        steps: 30,
        learning_rate: 0.0001,
    },
    Recipe {
        layers: 8,
        steps: 30,
        learning_rate: 0.000025,
    },
];

impl Recipe {
    pub fn apply(self, draft: &mut Draft) {
        draft.layers = self.layers;
        draft.steps = self.steps;
        draft.learning_rate = self.learning_rate;
    }
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct Trial {
    recipe: Recipe,
    edits: usize,
    edits_passed: usize,
    locality: usize,
    locality_passed: usize,
    baseline_passed: usize,
}

impl Trial {
    fn qualified(&self) -> bool {
        self.edits > 0
            && self.locality > 0
            && self.edits == self.edits_passed
            && self.locality == self.baseline_passed
            && self.locality == self.locality_passed
    }
}

pub(super) fn valid_selection(e: &super::Experiment) -> bool {
    if !e.draft.auto_recipe {
        return true;
    }
    let Some((chosen, earlier)) = e.trials.split_last() else {
        return false;
    };
    let d = &e.draft;
    let dev = d.evaluation.iter().filter(|case| case.development);
    let locality = dev.clone().filter(|case| case.kind == "locality").count();
    let edits = dev.count() - locality;
    chosen.qualified()
        && e.trials.iter().all(|t| {
            t.edits == edits
                && t.locality == locality
                && t.edits_passed <= edits
                && t.locality_passed <= locality
        })
        && chosen.recipe
            == (Recipe {
                layers: d.layers,
                steps: d.steps,
                learning_rate: d.learning_rate,
            })
        && e.trials
            .iter()
            .enumerate()
            .all(|(i, t)| RECIPES.get(i) == Some(&t.recipe))
        && earlier
            .iter()
            .all(|t| !t.qualified() && t.baseline_passed == t.locality)
        && e.provenance
            .as_ref()
            .is_some_and(|p| p["recipe"] == serde_json::json!(chosen.recipe))
}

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
    pub(super) trials: Vec<Trial>,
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
            trials: vec![],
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
        let rows = self
            .answers
            .iter()
            .zip(&self.draft.evaluation)
            .filter(|(_, case)| case.development);
        let qualified = rows.clone().all(|(row, case)| passed(row, case));
        if self.draft.auto_recipe {
            let edits = rows.clone().filter(|(_, case)| case.kind != "locality");
            let controls = rows.filter(|(_, case)| case.kind == "locality");
            let trial = Trial {
                recipe: *RECIPES.get(self.trials.len()).ok_or("Unexpected trial")?,
                edits: edits.clone().count(),
                edits_passed: edits.filter(|(row, case)| passed(row, case)).count(),
                locality: controls.clone().count(),
                locality_passed: controls
                    .clone()
                    .filter(|(row, case)| {
                        row.candidate
                            .as_ref()
                            .is_some_and(|a| a.passed && score(case, &a.text, a.truncated))
                    })
                    .count(),
                baseline_passed: controls
                    .filter(|(row, case)| {
                        row.baseline
                            .as_ref()
                            .is_some_and(|a| a.passed && score(case, &a.text, a.truncated))
                    })
                    .count(),
            };
            let baseline_ok = trial.baseline_passed == trial.locality;
            self.trials.push(trial);
            if !qualified && baseline_ok && self.trials.len() < RECIPES.len() {
                // Keep the original base answers, never mix candidates.
                for row in &mut self.answers {
                    row.candidate = None;
                }
                return Ok(b"retry\n");
            }
        }
        if qualified {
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
    fn auto_selection_requires_development_controls_in_each_language() {
        let mut d = draft();
        d.auto_recipe = true;
        assert_eq!(d.validate(true).unwrap_err(), "developmentCoverage");
        d = split();
        d.auto_recipe = true;
        d.evaluation[4].language = "ja".into();
        d.evaluation[5].language = "zh".into();
        assert_eq!(d.validate(true).unwrap_err(), "trialLanguages");
        d.evaluation[5].language = "ja".into();
        assert!(d.validate(true).is_ok());
    }

    #[test]
    fn automatic_retry_reuses_only_the_baseline_and_never_reads_final_scores() {
        let mut d = split();
        d.auto_recipe = true;
        for (first, second) in [("wrong", "answer"), ("wrong", "wrong"), ("answer", "wrong")] {
            let mut gate = Gate::new(&d);
            for i in [4, 5] {
                gate.record(i, "baseline", answer("answer")).unwrap();
                gate.record(
                    i,
                    "candidate",
                    answer(if i == 5 { first } else { "answer" }),
                )
                .unwrap();
            }
            if first == "answer" {
                assert_eq!(gate.decide().unwrap(), b"final\n");
                assert_eq!(gate.trials.len(), 1);
            } else {
                assert_eq!(gate.decide().unwrap(), b"retry\n");
                assert!(gate.record(0, "candidate", answer("answer")).is_err());
                assert!(gate.record(4, "baseline", answer("answer")).is_err());
                assert!(gate.decide().is_err());
                gate.record(4, "candidate", answer(second)).unwrap();
                assert!(gate.decide().is_err());
                gate.record(5, "candidate", answer("answer")).unwrap();
                let expected: &[u8] = if second == "answer" {
                    b"final\n"
                } else {
                    b"skip\n"
                };
                assert_eq!(gate.decide().unwrap(), expected);
                assert_eq!(gate.trials.len(), 2);
                assert_eq!(gate.trials[0].locality_passed, 0);
                assert_eq!(gate.trials[1].recipe.layers, 8);
            }
            assert!(gate.decide().is_err());
        }
    }

    #[test]
    fn no_retry_can_fix_an_incorrect_base_control() {
        let mut d = split();
        d.auto_recipe = true;
        let mut gate = Gate::new(&d);
        for i in [4, 5] {
            gate.record(i, "baseline", answer("wrong")).unwrap();
            gate.record(i, "candidate", answer("answer")).unwrap();
        }
        assert_eq!(gate.decide().unwrap(), b"skip\n");
        assert_eq!(gate.trials[0].baseline_passed, 0);
        assert_eq!(gate.trials[0].locality_passed, 1);
        assert_eq!(gate.finish(), Ok("skipped"));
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
