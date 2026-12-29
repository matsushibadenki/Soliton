import { readFileSync } from "node:fs";
import { createHash } from "node:crypto";
import assert from "node:assert/strict";
import { fiscalRuns } from "./knowledge-fiscal.mjs";

// Reserve this release until e06af8e8. No numbers from this release entered the engine.
export const metrics = {
  transport: {
    url: "https://www.mitsubishi-motors.com/en/newsroom/newsrelease/2025/20251027_1.html",
    sha: "44ea834d753de8caff299db387510cec1762d11da7dab484415bc48d60c8127c",
    probes: [
      [
        "fy",
        "414,767",
        "Read back the Production Total Volume for FY2025 YTD as printed.",
        "2025年度累計のProduction TotalのVolumeを原文どおりに転記。",
        "请照录2025财年累计的Production Total的Volume。",
      ],
      [
        "cy",
        "642,520",
        "Quote Production Total Volume for calendar year 2025 to date.",
        "暦年2025年の累計でProduction TotalのVolumeを抜き出して。",
        "请摘录2025自然年累计的Production Total的Volume。",
      ],
      [
        "fy",
        "57,928",
        "Copy the Volume under Domestic Sales Total for fiscal year 2025 to date. No calculation.",
        "2025年度累計のDomestic Sales TotalのVolumeを計算せずに転記。",
        "请原样写出2025财年累计Domestic Sales Total的Volume，无需计算。",
      ],
      [
        "cy",
        "103.2",
        "Transcribe Domestic Sales Total YoY for CY2025 YTD.",
        "2025暦年累計、Domestic Sales TotalのYoYの数値だけを転記。",
        "请抄写2025自然年累计Domestic Sales Total的YoY读数。",
      ],
      [
        "cy",
        "39,453",
        "Copy the Volume of Registrations Total in CY2025 YTD.",
        "2025暦年の累計でRegistrations TotalのVolumeを転記。",
        "请照录2025自然年累计Registrations Total的Volume。",
      ],
      [
        "fy",
        "96.1",
        "Quote Overseas Production YoY for FY2025 YTD.",
        "2025年度の累計でOverseas ProductionのYoYを抜き出して。",
        "请原样抄录2025财年累计Overseas Production的YoY。",
      ],
      [
        "math",
        "207383.5",
        "Compute the average of Domestic Production and Overseas Production by Volume for FY2025 YTD. Number only.",
        "2025年度累計のDomestic ProductionとOverseas ProductionのVolumeの平均値を数字で。",
        "计算2025财年累计Domestic Production和Overseas Production的Volume平均值。",
      ],
      [
        "math",
        "91125",
        "What is the sum of Registrations Total and Minicars Total by Volume in CY2025 YTD? Digits only.",
        "暦年2025年の累計でRegistrations TotalとMinicars TotalのVolumeの合計を数字のみで。",
        "请计算2025自然年累计Registrations Total和Minicars Total的Volume之和。",
      ],
      [
        "math",
        "28964",
        "Give half of Domestic Sales Total Volume for FY2025 YTD. Digits only.",
        "2025年度累計のDomestic Sales TotalのVolumeの半分を数字で。",
        "2025财年累计Domestic Sales Total的Volume的一半是多少？",
      ],
      [
        "ambiguous",
        null,
        "Copy Production Total Volume in 2025 YTD.",
        "2025年累計のProduction TotalのVolumeを転記。",
        "请抄录2025年累计Production Total的Volume。",
      ],
      [
        "ambiguous",
        null,
        "Copy Total Volume in FY2025 YTD.",
        "2025年度累計のTotalのVolumeを転記。",
        "请照录2025财年累计Total的Volume。",
      ],
      [
        "ambiguous",
        null,
        "Copy Production Total for CY2025 YTD.",
        "2025暦年の累計でProduction Totalを転記。",
        "请摘录2025自然年累计Production Total。",
      ],
      [
        "ambiguous",
        null,
        "Copy Domestic Production Volume for the full calendar year 2025.",
        "2025暦年通年のDomestic ProductionのVolumeを転記。",
        "请照录2025自然年全年Domestic Production的Volume。",
      ],
    ],
  },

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
