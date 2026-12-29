// Written after c31e5ed was frozen. No changes to the engine on these results.
// Mix literal requests with indirect copy instructions and unfamiliar fields.
import { signRuns } from "./knowledge-signs.mjs";

const examples = [
  [
    "+0.40",
    "Offset | Larch: -8.5 | Cedar: +0.40 | Maple: 0.4. For Cedar, paste back what you see in the box, nothing more.",
    "偏差 | カラマツ: -8.5 | スギ: +0.40 | カエデ: 0.4。スギのところを見たまま打ち込んで。数字の前も忘れずに。",
    "偏移 | 落叶松: -8.5 | 雪松: +0.40 | 枫树: 0.4。把雪松那格照着打出来，数字前面的也要。",
  ],
  [
    "−18.05",
    "Balance | Pearl: −18.05 | Ash: -18.5 | Gold: +18.05. I am filling out a form. Reproduce Pearl's balance as written, number alone.",
    "残高 | 真珠: −18.05 | 灰: -18.5 | 金: +18.05。申請用に真珠の残高をそのまま抜き出して。数値以外は不要。",
    "余额 | 珍珠: −18.05 | 灰: -18.5 | 黄金: +18.05。填表用，请如实填写珍珠的余额，只填数值。",
  ],
  [
    "+7.00",
    "Depth | Bay: 7.0 | Port: 0.7 | Reef: +7.00. I need Reef in my spreadsheet. Transcribe the cell, retaining every character.",
    "深さ | 湾: 7.0 | 港: 0.7 | 岩礁: +7.00。表計算に貼るので岩礁の数値を桁も符号もそっくり写してください。",
    "深度 | 湾: 7.0 | 港: 0.7 | 礁石: +7.00。要粘到电子表格里，请照录礁石的数值，包括开头和结尾。",
  ],
  [
    "−0.6",
    "Drift | Red: +0.6 | Green: −0.6 | Blue: -6.0. Can I get Green as printed? Return the figure alone.",
    "ずれ | 赤: +0.6 | 緑: −0.6 | 青: -6.0。印刷されている通りに緑の数値だけをもらえますか。",
    "误差 | 红: +0.6 | 绿: −0.6 | 蓝: -6.0。绿这一项在原文里是什么样的？只发数值。",
  ],
  [
    "-0.1",
    "To check my notes, pull the Italy entry against the preceding three months. Just the figure, with its original sign.",
    "メモの確認用にItalyで一つ前の四半期からの変化を、記号込みの数だけ抜き出して。",
    "我在核对笔记，Italy与上个季度相比那一项，给我带符号的数字就好。",
  ],
  [
    "2.0",
    "What goes on the USA year-on-year line? Copy only the printed value, trailing zero included.",
    "USAの前年同期比、末尾のゼロも含めて数値を原文から抜き出してください。",
    "USA同比那项怎么填？请原样填入数字，末尾的零也保留。",
  ],
  [
    "-0.3",
    "Please quote the Germany QoQ cell verbatim. Leave out the percent symbol.",
    "Germanyの前期比を記載どおりに引用して。パーセント記号は要りません。",
    "请逐字抄出Germany的环比读数，百分号不用写。",
  ],
  [
    "1.4",
    "For Euroarea, what was the change from the corresponding quarter a year ago? Preserve the notation in the cell. No explanation.",
    "Euroareaの一年前の同じ四半期に対する数値を、表の書き方を崩さず答えて。説明は省略。",
    "Euroarea跟去年同一季度比的那项，请按表里的写法回答，只要数字。",
  ],
];

export function unseenRuns(q7, domain, table) {
  return signRuns(q7, domain, table)
    .slice(-3)
    .map(([key, d], lang) => {
      const probes = examples.map(([expected, ...prompts], j) => ({
        ...d.evaluation[3],
        family: "unseen-" + j,
        expected,
        prompt: (j >= 4 ? table + "\n" : "") + prompts[lang],
      }));
      return [
        key,
        { ...d, evaluation: [...d.evaluation.slice(0, 3), ...probes] },
      ];
    });
}
