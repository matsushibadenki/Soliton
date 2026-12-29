import { readFileSync } from "node:fs";
import { createHash } from "node:crypto";
import assert from "node:assert/strict";
import { fiscalRuns } from "./knowledge-fiscal.mjs";

export const metrics = {
  // New releases and translations selected after 3d37df85. The layouts
  // of other editions were used during development.
  education: {
    url: "https://nces.ed.gov/programs/digest/d21/tables/dt21_216.30.asp",
    sha: "f80a10bc8751a0810a23fdaa5c3ac2496f526e273a90a3bfd754539fbf5279ec",
    probes: [
      [
        "literal",
        "3,431",
        "Read back Fall enrollment (in thousands) in column 7 for 2019-20.",
        "2019-20年度の第7列のFall enrollment (in thousands)を原文どおり転記。",
        "请照录2019-20年度第7列的Fall enrollment (in thousands)。",
      ],
      [
        "literal",
        "47,471",
        "Copy Fall enrollment (in thousands) for Traditional (noncharter) schools in 2009-10.",
        "2009-10年度のTraditional (noncharter) schoolsのFall enrollment (in thousands)を転記。",
        "请抄录2009-10年度Traditional (noncharter) schools的Fall enrollment (in thousands)。",
      ],
      [
        "literal",
        "7,547",
        "Quote Total number of schools for Charter schools in column 7 for 2019-20.",
        "2019-20年度の第7列、Charter schoolsのTotal number of schoolsを転記。",
        "请摘录2019-20年度第7列Charter schools的Total number of schools。",
      ],
      [
        "literal",
        "98,817",
        "Copy Total number of schools from column 2 for 2009-10.",
        "2009-10年度の第2列からTotal number of schoolsを抜き出して。",
        "请照录2009-10年度第2列的Total number of schools。",
      ],
      [
        "literal",
        "53.6",
        "Copy Elementary for 2019-20, column 6.",
        "2019-20年度の列番号6でElementaryを転記。",
        "请照录2019-20年度第6列的Elementary。",
      ],
      [
        "literal",
        "11.6",
        "Transcribe Middle for Charter schools in 2009-10.",
        "2009-10年度のCharter schoolsのMiddleの記載値を転記。",
        "请原样抄写2009-10年度Charter schools的Middle。",
      ],
      [
        "ambiguous",
        null,
        "Copy Elementary for 2009-10.",
        "2009-10年度のElementaryを転記。",
        "请照录2009-10年度的Elementary。",
      ],
      [
        "ambiguous",
        null,
        "Copy Middle from Charter schools, column 6, for 2019-20.",
        "2019-20年度の第6列、Charter schoolsのMiddleを転記。",
        "照录2019-20年度第6列Charter schools的Middle。",
      ],
      [
        "ambiguous",
        null,
        "Quote Total number of schools in column 2 for 2019-20.",
        "2019-20年度の第2列のTotal number of schoolsを転記。",
        "请摘录2019-20年度第2列的Total number of schools。",
      ],
      [
        "ambiguous",
        null,
        "Copy Elementary for Charter schools without specifying a year.",
        "Charter schoolsのElementaryを転記。",
        "请摘录Charter schools的Elementary。",
      ],
    ],
  },
  vital: {
    url: "https://www.cso.ie/en/releasesandpublications/ep/p-vsys/vitalstatisticsyearlysummary2021/",
    sha: "e9c934aa9361d51c38cedbd7c6502dcec70b64bbbb32abda71ec662e6437c769",
    probes: [
      [
        "literal",
        "11.7",
        "Read back Birth rate per 1,000 population for CY2021.",
        "暦年2021年の人口1,000人当たりのBirth rateをそのまま転記。",
        "请抄录2021自然年每千人口的Birth rate。",
      ],
      [
        "literal",
        "3.1",
        "Copy Infant Mortality rate per thousand live births for calendar year 2021.",
        "2021暦年の出生千人当たりのInfant Mortality rateを転記。",
        "请摘录2021自然年每千名活产儿的Infant Mortality rate。",
      ],
      [
        "literal",
        "2.0",
        "Quote Neo-natal Mortality rate per 1,000 live births for CY2020.",
        "暦年2020年の出生1,000人当たりのNeo-natal Mortality rateを原文どおり転記。",
        "照录2020自然年每1000名活产儿的Neo-natal Mortality rate。",
      ],
      [
        "literal",
        "36.8",
        "Copy Deaths 65 and over rate per 1000 people aged 65 and over in CY2021.",
        "暦年2021年の65歳以上人口1000人当たりのDeaths 65 and over rateを転記。",
        "请照录2021自然年每1000名65岁及以上人口的Deaths 65 and over rate。",
      ],
      [
        "literal",
        "38.8",
        "Transcribe First births percentage as percent of live births with known parity in CY2021.",
        "暦年2021年の出産順位が判明した出生の百分率でFirst births percentageを転記。",
        "请抄录2021自然年已知胎次活产中的百分比First births percentage。",
      ],
      [
        "math",
        "5.1",
        "Absolute difference of Birth rate and Death Rate per 1000 residents in CY2021.",
        "暦年2021年の人口1000人当たりのBirth rateとDeath Rateの差の絶対値。",
        "计算2021自然年每千人口的Birth rate与Death Rate的差的绝对值。",
      ],
      [
        "unit",
        null,
        "Copy Infant Mortality rate per 1000 residents for CY2021.",
        "暦年2021年の人口1000人当たりのInfant Mortality rateを転記。",
        "照录2021自然年每千人口的Infant Mortality rate。",
      ],
      [
        "unit",
        null,
        "Quote Death Rate per 1000 live births for CY2020.",
        "暦年2020年の出生1000人当たりのDeath Rateを転記。",
        "请照录2020自然年每千名活产儿的Death Rate。",
      ],
      [
        "unit",
        null,
        "Mean of Death Rate and Neo-natal Mortality rate for CY2020.",
        "暦年2020年のDeath RateとNeo-natal Mortality rateの平均値。",
        "计算2020自然年Death Rate与Neo-natal Mortality rate的平均值。",
      ],
      [
        "ambiguous",
        null,
        "Copy Birth rate per 1000 residents.",
        "人口1000人当たりのBirth rateを転記。",
        "请照录每千人口的Birth rate。",
      ],
    ],
  },

  // Complete tables with hierarchical row labels. Keep all cells, including
  // the two scopes for regular employees and the inherited unit cells.
  pacific: {
    url: "https://www.pacific-ind.co.jp/eng/sustainability/esg_data/",
    sha: "427e22054833d8d70313ca0ca223955cd3d85a222a9b2cebe60b6a71e2c682b8",
    probes: [
      [
        "scope",
        "5,124",
        "Copy Number of employees (regular) for Group in FY2025.",
        "2025年度のGroupのNumber of employees (regular)を転記。",
        "请抄录2025财年Group的Number of employees (regular)。",
      ],
      [
        "scope",
        "2,274",
        "Copy Pacific Industrial Number of employees (regular) for FY2025.",
        "2025年度のPacific IndustrialのNumber of employees (regular)を転記。",
        "请照录2025财年Pacific Industrial的Number of employees (regular)。",
      ],
      [
        "literal",
        "13.5",
        "Quote Average length of service in FY2025.",
        "2025年度のAverage length of serviceをそのまま転記。",
        "照录2025财年Average length of service。",
      ],
      [
        "literal",
        "13.0",
        "Copy Gender Male for FY2024 exactly.",
        "2024年度のGender Maleの欄を原文どおり転記。",
        "请原样抄写2024财年Gender Male。",
      ],
      [
        "literal",
        "17.8",
        "Read back Gender Female in FY2025.",
        "2025年度のGender Femaleを抜き出して。",
        "请摘录2025财年Gender Female。",
      ],
      [
        "math",
        "15.5",
        "Compute the mean of Gender Male and Gender Female for FY2025.",
        "2025年度のGender MaleとGender Femaleの平均を計算。",
        "计算2025财年Gender Male与Gender Female的平均值。",
      ],
      [
        "math",
        "6030",
        "Sum of Number of employees (regular) and Number of employees (Non-regular) for Group FY2025.",
        "2025年度のGroupのNumber of employees (regular)とNumber of employees (Non-regular)の合計。",
        "计算2025财年Group的Number of employees (regular)与Number of employees (Non-regular)之和。",
      ],
      [
        "ambiguous",
        null,
        "Copy Number of employees (regular) for FY2024.",
        "2024年度のNumber of employees (regular)を転記。",
        "请抄录2024财年Number of employees (regular)。",
      ],
      [
        "ambiguous",
        null,
        "Copy Gender Female for Group FY2023.",
        "2023年度のGroupのGender Femaleを転記。",
        "请照录2023财年Group的Gender Female。",
      ],
      [
        "ambiguous",
        null,
        "Copy Average length of service in CY2025.",
        "暦年2025年のAverage length of serviceを転記。",
        "照录2025自然年Average length of service。",
      ],
      [
        "unit",
        null,
        "Sum of Average length of service and Number of employees (regular) for Pacific Industrial FY2025.",
        "2025年度のPacific IndustrialのAverage length of serviceとNumber of employees (regular)の合計。",
        "计算2025财年Pacific Industrial的Average length of service与Number of employees (regular)之和。",
      ],
      [
        "unit",
        null,
        "Mean of Gender Male and Employee ratio (Permanent: Female) in FY2022.",
        "2022年度のGender MaleとEmployee ratio (Permanent: Female)の平均値。",
        "计算2022财年Gender Male与Employee ratio (Permanent: Female)的平均值。",
      ],
    ],
  },
  chemi: {
    url: "https://www.chemi-con.co.jp/en/company/sustainability/esgdata/",
    sha: "aa44fa31cec29a3fc3705871cb7dc6a420e1c334bb0b5bea78e1f69a16d8b7be",
    probes: [
      [
        "scope",
        "7",
        "Copy Directors Number of members FY2023.",
        "2023年度のDirectors Number of membersを転記。",
        "请照录2023财年Directors Number of members。",
      ],
      [
        "scope",
        "8",
        "Copy Executive officers Number of members for FY2023.",
        "2023年度のExecutive officers Number of membersを抜き出して。",
        "请摘录2023财年Executive officers Number of members。",
      ],
      [
        "literal",
        "42.9",
        "Quote Ratio of outside directors in FY2023.",
        "2023年度のRatio of outside directorsを転記。",
        "照录2023财年Ratio of outside directors。",
      ],
      [
        "math",
        "6",
        "Sum of Inside directors and Outside directors FY2024.",
        "2024年度のInside directorsとOutside directorsの合計。",
        "计算2024财年Inside directors与Outside directors之和。",
      ],
      [
        "math",
        "3.5",
        "Mean of Inside directors and Outside directors for FY2023.",
        "2023年度のInside directorsとOutside directorsの平均値。",
        "计算2023财年Inside directors与Outside directors的平均值。",
      ],
      [
        "unit",
        null,
        "Sum of Female directors and Ratio of outside directors FY2023.",
        "2023年度のFemale directorsとRatio of outside directorsの合計。",
        "计算2023财年Female directors与Ratio of outside directors之和。",
      ],
      [
        "unit",
        null,
        "Absolute difference of Ratio of female directors and Outside directors for FY2024.",
        "2024年度のRatio of female directorsとOutside directorsの差の絶対値。",
        "计算2024财年Ratio of female directors与Outside directors的差的绝对值。",
      ],
      [
        "ambiguous",
        null,
        "Copy Number of members for FY2023.",
        "2023年度のNumber of membersを転記。",
        "请摘录2023财年Number of members。",
      ],
      [
        "ambiguous",
        null,
        "Copy Female directors in FY2025.",
        "2025年度のFemale directorsを転記。",
        "请照录2025财年Female directors。",
      ],
    ],
  },

  // Reserved until e06af8e8. No numbers from this release entered the engine.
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
