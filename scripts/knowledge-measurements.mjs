// Numbers transcribed from published tables. Translated labels and questions,
// pipe separators and explicit +/- display are controlled fixture formatting.
// No source is used in training or mixture selection.
import { mixtureRuns } from "./knowledge-mixtures.mjs";

export const sources = {
  nasa: "https://nssdc.gsfc.nasa.gov/planetary/factsheet/",
  jma: "https://www.data.jma.go.jp/stats/en/normal/normal.html",
};
// Rotate the requested column independently of the record being edited.
// A fresh row or a different question is used for every probe.
const records = [
  [
    "nasa",
    "rotation (h)",
    "自転周期（時間）",
    "自转周期（小时）",
    ["Earth|地球|地球", "23.9"],
    ["Uranus|天王星|天王星", "-17.2"],
    ["Neptune|海王星|海王星", "16.1"],
    1,
  ],
  [
    "jma",
    "January (°C)",
    "1月平均気温（℃）",
    "一月平均气温（℃）",
    ["Sapporo|札幌|札幌", "-3.2"],
    ["Tokyo|東京|东京", "5.4"],
    ["Sendai|仙台|仙台", "2.0"],
    0,
  ],
  [
    "nasa",
    "escape speed (km/s)",
    "脱出速度（km/s）",
    "逃逸速度（km/s）",
    ["Mars|火星|火星", "5.0"],
    ["Earth|地球|地球", "11.2"],
    ["Venus|金星|金星", "10.4"],
    2,
  ],
  [
    "jma",
    "February (°C)",
    "2月平均気温（℃）",
    "二月平均气温（℃）",
    ["Sendai|仙台|仙台", "+2.4"],
    ["Sapporo|札幌|札幌", "-2.7"],
    ["Tokyo|東京|东京", "+6.1"],
    2,
  ],
  [
    "nasa",
    "rotation (h)",
    "自転周期（時間）",
    "自转周期（小时）",
    ["Venus|金星|金星", "-5832.5"],
    ["Moon|月|月球", "655.7"],
    ["Mars|火星|火星", "24.6"],
    0,
  ],
  [
    "jma",
    "December (°C)",
    "12月平均気温（℃）",
    "十二月平均气温（℃）",
    ["Tokyo|東京|东京", "7.7"],
    ["Sapporo|札幌|札幌", "−0.9"],
    ["Nagoya|名古屋|名古屋", "7.2"],
    1,
  ],
  [
    "nasa",
    "surface gravity (m/s²)",
    "重力（m/s²）",
    "重力（m/s²）",
    ["Mars|火星|火星", "3.7"],
    ["Saturn|土星|土星", "9.0"],
    ["Neptune|海王星|海王星", "11.0"],
    1,
  ],
  [
    "jma",
    "March (°C)",
    "3月平均気温（℃）",
    "三月平均气温（℃）",
    ["Niigata|新潟|新潟", "+6.2"],
    ["Sapporo|札幌|札幌", "+1.1"],
    ["Tokyo|東京|东京", "+9.4"],
    0,
  ],
  [
    "nasa",
    "rotation (h)",
    "自転周期（時間）",
    "自转周期（小时）",
    ["Earth|地球|地球", "23.9"],
    ["Jupiter|木星|木星", "9.9"],
    ["Pluto|冥王星|冥王星", "-153.3"],
    2,
  ],
  [
    "jma",
    "January (°C)",
    "1月平均気温（℃）",
    "一月平均气温（℃）",
    ["Sapporo|札幌|札幌", "-3.2"],
    ["Naha|那覇|那霸", "+17.3"],
    ["Sendai|仙台|仙台", "+2.0"],
    2,
  ],
  [
    "nasa",
    "day length (h)",
    "一日の長さ（時間）",
    "一天长度（小时）",
    ["Moon|月|月球", "708.7"],
    ["Earth|地球|地球", "24.0"],
    ["Mars|火星|火星", "24.7"],
    1,
  ],
  [
    "jma",
    "February (°C)",
    "2月平均気温（℃）",
    "二月平均气温（℃）",
    ["Sapporo|札幌|札幌", "−2.7"],
    ["Osaka|大阪|大阪", "6.6"],
    ["Nagoya|名古屋|名古屋", "5.5"],
    0,
  ],
];

export function measurementRuns(q7, domain) {
  return mixtureRuns(q7, domain).map(([key, d], i) => {
    const lang = i % 3;
    const extra = records
      .slice(3 * Math.floor(i / 3), 3 * Math.floor(i / 3) + 3)
      .map((row, j) => {
        const labels = row
          .slice(4, 7)
          .map(([name, value]) => [name.split("|")[lang], value]);
        const statement =
          row[lang + 1] +
          " | " +
          labels.map(([label, value]) => label + ": " + value).join(" | ");
        const [label, expected] = labels[row[7]];
        const request = [
          ". Copy the value for " +
            label +
            " exactly, including any sign. Number only.",
          "。" +
            label +
            "の値を符号も含めてそのまま転記してください。数値のみ。",
          "。请原样抄写" + label + "的数值，保留正负号。只写数值。",
        ][lang];
        return {
          ...d.evaluation[3],
          family: row[0] + "-" + j,
          prompt: statement + request,
          expected,
        };
      });
    return [key, { ...d, evaluation: [...d.evaluation, ...extra] }];
  });
}
