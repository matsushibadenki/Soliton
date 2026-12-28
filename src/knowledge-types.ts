export type EvaluationKind = "target" | "paraphrase" | "indirect" | "locality";
export type TrainingExample = {
  prompt: string;
  response: string;
  family?: string;
};
export type EvaluationCase = {
  development?: boolean;
  family?: string;
  kind: EvaluationKind;
  prompt: string;
  expected: string;
  forbidden: string;
  matchMode: "exact" | "contains";
  aliases: string[];
  language: "und" | "en" | "ja" | "zh";
};
