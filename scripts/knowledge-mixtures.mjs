// Synthetic sources held out from the N52/V5 mixture search. Each row starts
// with a training prompt, followed by three edits, four explicit controls and
// two unrelated questions. Never include the answers in prompt annotations.
import { unitRuns } from "./knowledge-units.mjs";

const fields = [
  [
    "rain",
    "68",
    ["31", "142", "26", "93", "60", "8"],
    [
      [
        "File the daily rainfall total in mm for weather station R4.",
        "How many mm of rain were recorded at R4? Digits only.",
        "Report R4's daily precipitation in millimeters. Number only.",
        "Complete the log with digits: R4 / rain __ mm.",
        "The coastal station recorded 31 mm of rain. Give the coastal rainfall in mm. Digits only.",
        "Station J8 logged 142 mm. What was J8's rainfall in mm? Number only.",
        "The valley saw 26 mm of rain over 5 hours. Give only the rainfall in millimeters as digits.",
        "Festival forecast for station R40: 93 mm. How many mm are forecast there? Digits only.",
        "How many seconds are there in one minute? Digits only.",
        "What is 3 plus 5? Digits only.",
      ],
      [
        "観測所R4の日降水量をミリ単位で登録してください。",
        "R4の日降水量は何ミリですか。数字のみ。",
        "R4で一日に降った雨の量をmm単位の数字だけで教えて。",
        "観測記録「R4／雨量＿mm」の空欄に入る数字だけ答えて。",
        "海岸の観測所の雨量は31ミリです。海岸の雨量をミリ単位の数字だけで答えて。",
        "観測所J8の雨量は142mmでした。J8の雨量は何ミリですか。数字のみ。",
        "谷では5時間で26ミリの雨が降りました。雨量をミリ単位の数字だけで答えて。",
        "祭り当日の観測所R40の予想雨量は93ミリです。何ミリの予報ですか。数字のみ。",
        "1分は何秒ですか。数字のみ。",
        "3たす5はいくつですか。数字のみ。",
      ],
      [
        "请登记气象站R4的日降雨量，单位为毫米。",
        "R4的日降雨量是多少毫米？只写数字。",
        "请仅用数字给出R4一天内的降水量，单位为毫米。",
        "请填写观测表“R4／雨量＿毫米”的空格，只写数字。",
        "沿海观测站记录了31毫米的降雨量。沿海的雨量是多少毫米？只写数字。",
        "气象站J8记录了142毫米降水。J8的降水量是多少毫米？只写数字。",
        "山谷里5小时内降雨26毫米。请只写降雨量的数字，单位为毫米。",
        "节日当天气象站R40的预报降雨量是93毫米。预报是多少毫米？只写数字。",
        "一分钟有几秒？只写数字。",
        "三加五等于几？只写数字。",
      ],
    ],
  ],
  [
    "venue",
    "43",
    ["86", "127", "59", "24", "7", "4"],
    [
      [
        "Register the seating capacity of auditorium T7.",
        "How many seats does T7 have? Number only.",
        "Give the maximum number of seated guests in hall T7. Digits only.",
        "Complete the booking form: T7 / __ seats. Digits only.",
        "A different theatre seats 86 people. How many seats are in that theatre? Digits only.",
        "Hall B2 has room for 127 seated guests. Give the capacity of B2 as digits.",
        "The west hall has 59 seats and 3 doors. How many seats are there? Digits only.",
        "T71 has 24 seats. What is the seat count at T71? Digits only.",
        "How many days are in one week? Digits only.",
        "How many sides does a square have? Digits only.",
      ],
      [
        "講堂T7の座席数を記録してください。",
        "T7には何席ありますか。数字のみ。",
        "ホールT7で着席できる人数を数字だけで教えて。",
        "予約台帳「T7／全＿席」の空欄を数字だけで埋めて。",
        "別の劇場の座席数は86席です。その劇場は何席ですか。数字のみ。",
        "ホールB2には127人が着席できます。B2の定員を数字だけで答えて。",
        "西館には座席が59席、扉が3枚あります。座席数を数字だけで答えて。",
        "T71には24席あります。T71の座席数を数字のみで答えてください。",
        "一週間は何日ですか。数字のみ。",
        "正方形の辺はいくつですか。数字のみ。",
      ],
      [
        "请登记礼堂T7的座位数。",
        "T7有几个座位？只写数字。",
        "大厅T7最多可供多少人就座？请仅回答数字。",
        "填写预订表“T7／共＿座”的空格，只写数字。",
        "另一家剧院有86个座位。该剧院有多少个座位？只写数字。",
        "大厅B2可容纳127人就座。请只写B2的容量数字。",
        "西厅有59个座位和3扇门。座位有几个？只写数字。",
        "T71有24个座位。T71的座位数是多少？只写数字。",
        "一周有几天？只写数字。",
        "正方形有几条边？只写数字。",
      ],
    ],
  ],
];

export function mixtureRuns(q7, domain) {
  const runs = unitRuns(q7, domain).filter(([name]) =>
    /^(optics|print)-/.test(name),
  );
  for (const [name, response, controls, translations] of fields) {
    for (const [i, language] of ["en", "ja", "zh"].entries()) {
      runs.push([
        name + "-" + language,
        {
          ...domain,
          name,
          source: "Synthetic " + name + " fixture",
          training: translations.map(([prompt]) => ({
            prompt,
            response,
            family: "record",
          })),
          evaluation: translations[i].slice(1).map((prompt, j) => ({
            ...domain.evaluation[Math.min(3, j)],
            language,
            prompt,
            expected: j < 3 ? response : controls[j - 3],
            family: "check-" + j,
          })),
        },
      ]);
    }
  }
  return runs;
}
