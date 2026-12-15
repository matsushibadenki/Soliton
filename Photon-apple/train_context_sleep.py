"""Offline confidence transfer for the optional PHOTON retrieval path."""
import argparse
import json
import os

from context_semantic import Passage, SemanticReader, select_evidence


# Independent teaching descriptions, alternative evidence of the same fact,
# and less explicit student questions. No identifiers from a user session.
LESSONS = (
    ("A refrigerated cabinet preserves food at a low temperature.",
     "Chilling the groceries keeps them fresh.",
     "keeping produce from spoiling in the cold", "低温で食材を長持ちさせる方法", "低温延长食材保质期的办法"),
    ("A centrifuge separates particles using rapid rotation.",
     "Fast spinning sorts the mixture by density.",
     "sorting material by spinning it", "回転で混合物を分ける方法", "靠旋转分离混合物的办法"),
    ("A photovoltaic panel converts sunlight into electricity.",
     "Solar cells generate electric power from daylight.",
     "getting power from the sun", "日光から電力を得る仕組み", "用阳光发电的方式"),
    ("The observatory uses a telescope to magnify distant stars.",
     "An optical instrument enlarges the view of remote celestial objects.",
     "seeing faraway planets up close", "遠くの天体を大きく見る道具", "放大远处天体的工具"),
    ("The kiln hardens clay by firing it at high temperatures.",
     "Pottery is baked until it becomes rigid.",
     "baking a soft pot until it is firm", "粘土を焼き固める設備", "把泥坯烧硬的设备"),
    ("A loom interlaces warp and weft threads to create cloth.",
     "Fabric is made by weaving strands together.",
     "crossing yarn to produce fabric", "縦糸と横糸を交差させて布を作る方法", "把经纬线交织成布的方法"),
    ("A prism splits white light into a spectrum of colors.",
     "A transparent wedge separates a beam into rainbow hues.",
     "making a rainbow from a white beam", "白い光を虹色に分ける仕組み", "把白光分成彩虹色的原理"),
    ("The orchard uses bees to pollinate its fruit trees.",
     "Insects carry pollen from blossom to blossom.",
     "insects helping blossoms bear fruit", "虫が花粉を運んで実をつける仕組み", "靠昆虫传粉结果的方式"),
    ("The orchestra follows a conductor's baton to maintain tempo.",
     "The musicians keep time by watching their leader's gestures.",
     "keeping the players in rhythm with a wave of the hand", "手の動きで演奏の速さをそろえる方法", "用手势统一演奏速度的方式"),
    ("The library lends books to registered readers.",
     "Members can borrow printed volumes to take home.",
     "taking a novel home on loan", "小説を借りて家に持ち帰る手続き", "借小说回家阅读的手续"),
    ("A turbine turns moving air into electrical power.",
     "Wind drives a generator to produce electricity.",
     "using a breeze to power the lights", "風の力で電気を作る仕組み", "利用风力发电的方法"),
    ("A microscope reveals the structure of tiny cells.",
     "A magnifying instrument makes individual bacteria visible.",
     "examining organisms too small for the naked eye", "肉眼で見えない微生物を観察する道具", "观察肉眼看不见的微生物的工具"),
)
QUESTIONS = ("which number describes {}", "{}は何番ですか", "{}，记录编号是多少")


TRANSLATIONS = {
    "ja": (
        ("冷蔵庫は食品を低い温度で保存する。", "食料品を冷やして鮮度を保つ。"),
        ("遠心分離機が高速回転で粒子を分離する。", "勢いよく回すと密度の違いで成分が分かれる。"),
        ("太陽電池パネルは光を電気に変換する。", "日差しを利用して発電する。"),
        ("天文台の望遠鏡は遠方の星を拡大する。", "光学機器で離れた天体の像を大きくする。"),
        ("窯の高熱で陶土を硬化させる。", "陶器は硬くなるまで焼かれる。"),
        ("織機は経糸と緯糸を組み合わせて生地を作る。", "糸を織り合わせて布ができる。"),
        ("プリズムは白色光を色のスペクトルに分解する。", "透明なくさびが光線を虹の各色に分ける。"),
        ("果樹園ではミツバチに受粉を助けてもらう。", "昆虫が花から花へ花粉を届ける。"),
        ("楽団は指揮棒に合わせてテンポを保つ。", "演奏者は指揮者の身振りを見て拍子を取る。"),
        ("図書館は登録した読者に本を貸し出す。", "会員は書籍を借りて持ち帰れる。"),
        ("風車が空気の流れを電力に変える。", "風が発電機を動かして電気を生む。"),
        ("顕微鏡は微小な細胞の構造を映す。", "拡大装置を使えば細菌が一つずつ見える。"),
    ),
    "zh": (
        ("冰箱以较低的温度储存食品。", "冷藏食物可以保持新鲜。"),
        ("离心机通过高速旋转分离颗粒。", "快速转动使混合物按密度分层。"),
        ("光伏板把阳光转化为电能。", "太阳能电池借助日照产生电力。"),
        ("天文台利用望远镜放大远处的星星。", "光学仪器扩大遥远天体的影像。"),
        ("窑炉通过高温烧制使黏土变硬。", "陶器经过烘烧变得坚硬。"),
        ("织机将经纱和纬纱交错制成织物。", "纱线编织在一起形成布料。"),
        ("棱镜将白光分解为彩色光谱。", "透明楔形体把光束分成彩虹般的颜色。"),
        ("果园利用蜜蜂给果树授粉。", "昆虫把花粉从一朵花带到另一朵花。"),
        ("乐团跟随指挥棒保持节奏。", "乐手通过观察指挥的动作把握节拍。"),
        ("图书馆向注册读者出借书籍。", "会员可以借阅图书并带回家。"),
        ("风力涡轮机把流动的空气转化为电能。", "风带动发电机产生电力。"),
        ("显微镜显示微小细胞的结构。", "放大仪器使单个细菌清晰可见。"),
    ),
}


def teaching_rows(reader):
    for index, lesson in enumerate(LESSONS):
        source, equivalent, *hints = lesson
        teacher_pair = [Passage(0, source, "0001"), Passage(1, LESSONS[(index + 1) % len(LESSONS)][0], "0002")]
        teacher = select_evidence(teacher_pair, reader.scores(QUESTIONS[0].format(equivalent), teacher_pair))
        if teacher is None or teacher.code != "0001":
            continue
        for language, template, hint in zip(("en", "ja", "zh"), QUESTIONS, hints, strict=True):
            texts = TRANSLATIONS.get(language, LESSONS)
            source, equivalent = texts[index][:2]
            distractor = texts[(index + 1) % len(texts)][0]
            for kind, other in (("unique", distractor), ("shared", equivalent)):
                rows = [Passage(0, source, "0001"), Passage(1, other, "0002")]
                scores, similarity = reader.compare(template.format(hint), rows)
                evidence = select_evidence(rows, scores)
                yield language, kind, similarity, evidence.code if evidence else None


def replay_rows(reader):
    from benchmark_context_exact import probe_cases
    from context_photon import FIELD, implicit_answer, prepare
    from context_semantic import passages, SemanticLookup
    for _, case, _ in probe_cases():
        question, entries, language = prepare(json.dumps(case, ensure_ascii=False))
        route = implicit_answer(question, entries, language, allow_semantic=True)
        if isinstance(route, SemanticLookup):
            rows = passages(entries, FIELD)
            scores, similarity = reader.compare(route.question, rows)
            evidence = select_evidence(rows, scores)
            if evidence:
                yield language, "replay", similarity, evidence.code


def fit(samples):
    """Fit a one-dimensional separator per script, protecting old decisions."""
    limits = {}
    for language in ("en", "ja", "zh"):
        retained, shared = [], []
        for script, kind, similarity, answer in samples:
            if script != language:
                continue
            if kind == "shared":
                shared.append(similarity)
            elif answer == "0001" or kind == "replay":
                retained.append(similarity)
        # No accepted seed or replay answer may be vetoed. Among separators
        # satisfying that constraint, maximize rejection then maximize margin.
        if not retained:
            raise ValueError(f"No accepted examples for {language}")
        boundary = max(retained)
        candidates = [value for value in shared if value > boundary]
        if not candidates:
            raise ValueError(f"No separable shared examples for {language}")
        limits[language] = round((boundary + min(candidates)) / 2, 6)
        if limits[language] <= boundary:
            raise ValueError(f"Insufficient separation for {language}")
    return limits


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=os.environ.get("SOLITON_PHOTON_SEMANTIC_DIR"))
    args = parser.parse_args()
    if not args.model:
        parser.error("Supply --model or SOLITON_PHOTON_SEMANTIC_DIR")
    reader = SemanticReader(args.model)
    lessons = list(teaching_rows(reader))
    replay = list(replay_rows(reader))
    print(json.dumps({"lessons": len(lessons), "replayed": len(replay),
                      "withoutReplay": fit(lessons), "withReplay": fit(lessons + replay)}, indent=2))
