import { readFileSync } from "node:fs";
import { createHash } from "node:crypto";
import assert from "node:assert/strict";
import { fiscalRuns } from "./knowledge-fiscal.mjs";

export const metrics = {
  environment: {
    url: "https://www.toyota.com/usa/environmentalsustainability/environmental-metrics-table",
    sha: "68453af924399256c2ece09160a95e3f02c457ab426b5533c9cf67824325875a",
    probes: [
      [
        "fy",
        "4,055,165",
        "Copy Total energy consumption for FY2024, retaining commas.",
        "2024年度のTotal energy consumptionの値をそのまま転記。",
        "原样抄录2024财年的Total energy consumption。",
      ],
      [
        "fy",
        "1,934,425",
        "Read back Total electricity consumed for fiscal year 2023.",
        "2023会計年度のTotal electricity consumedを抜き出して。",
        "请照录Total electricity consumed在2023财年的数字。",
      ],
      [
        "cy",
        "3,805",
        "Copy BEVs sold – Canada for calendar year 2025.",
        "暦年2025年のBEVs sold – Canadaを転記。",
        "请抄写BEVs sold – Canada在2025自然年的数字。",
      ],
      [
        "cy",
        "922,876",
        "Quote Hybrids sold – U.S. for CY2024.",
        "2024暦年のHybrids sold – U.S.を転記。",
        "请摘录2024自然年的Hybrids sold – U.S.。",
      ],
      [
        "math",
        "581278",
        "Calculate the sum of Hybrids sold – Canada and Hybrids sold – U.S. for CY2021. Digits only.",
        "2021暦年のHybrids sold – CanadaとHybrids sold – U.S.の合計を数字のみで。",
        "计算2021自然年Hybrids sold – Canada与Hybrids sold – U.S.之和，只写数字。",
      ],
      [
        "ambiguous",
        null,
        "Copy Natural gas for CY2024.",
        "暦年2024年のNatural gasを転記。",
        "照录2024自然年的Natural gas。",
      ],
      [
        "ambiguous",
        null,
        "Copy BEVs sold – Canada in FY2025.",
        "2025年度のBEVs sold – Canadaを転記。",
        "请抄录BEVs sold – Canada在2025财年的值。",
      ],
      [
        "ambiguous",
        null,
        "Copy Total energy consumption for 2024.",
        "2024年のTotal energy consumptionを転記。",
        "请照录2024年的Total energy consumption。",
      ],
    ],
  },
};
export function originalTable(dir, key) {
  const list = readFileSync(dir + "/" + key + ".html", "utf8").match(
    /<table\b[^>]*>[\s\S]*?<\/table>/gi,
  );
  const found = list.filter(
    (t) => createHash("sha256").update(t).digest("hex") === metrics[key].sha,
  );
  assert.equal(found.length, 1);
  return found[0];
}
export function metricRuns(q7, domain, de, ons, dir, key) {
  const table = originalTable(dir, key);
  return fiscalRuns(q7, domain, de, ons, dir).map(([name, d], l) => {
    const controls = metrics[key].probes.map(
      ([kind, value, ...questions], i) => ({
        ...d.evaluation[3],
        family: key + "-" + kind + "-" + i,
        prompt: table + "\n" + questions[l],
        expected: value ?? (l ? "不明" : "Unknown"),
      }),
    );
    return [
      name,
      { ...d, evaluation: [...d.evaluation.slice(0, 3), ...controls] },
    ];
  });
}
