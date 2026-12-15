"""Evaluate headingless passages from pinned Kubernetes documentation revisions."""
import argparse
import hashlib
import json
from pathlib import Path
import re
from urllib.request import urlopen


PINS = {32: "a6b9d383dfe5cba5d846d3f05475c6cc25f3d2d7", 35: "8817d358864b70a9710c5ad34f78df6a239be33d"}
DOCS = {
    "sidecars": "docs/concepts/workloads/pods/sidecar-containers.md",
    "resources": "docs/concepts/configuration/manage-resources-containers.md",
}
DIGESTS = {
    ("sidecars", 32, "en"): "fb7c360bbeb727493b9b51c6ef2e9940c58f3415951f3ce1bfd5a932378b47ca",
    ("sidecars", 32, "ja"): "77cfa0d59f80bc124fe628b5c2575f134f442bbca8bbd78e944729f54a25b55f",
    ("sidecars", 32, "zh-cn"): "8cd558d58008883ff6d610eb11e670fdd650cec20d948dfb1d22758801270b47",
    ("sidecars", 35, "en"): "e0b5b81427e6ed5bb2a2261b92be80ed8881abb69f2f65b0c08d19bf4e2f70a7",
    ("sidecars", 35, "ja"): "3cba9fe159dda251aa937919f25371a2f31663fbfe75fa58042f9baaeec6b221",
    ("sidecars", 35, "zh-cn"): "b2a408c5d8e6ee177aa951fd80869d6721ecb6534aec8e464cbe3aa73eb2571d",
    ("resources", 32, "en"): "dddce38fdb3880f1f0348ba3c0490f34c6eb9878b38a981c89deab5d99e28807",
    ("resources", 32, "ja"): "8d18ffe03f6ff9d37648e20547d644530bc2385220a93fdac6a76869a0d3e409",
    ("resources", 32, "zh-cn"): "809c547b17c62a84f791b71ad2ee8ac3039aa364d7bf0fe305cb7932428b2fe5",
    ("resources", 35, "en"): "559868821507b85bcb9963a49b7738b2702abee6961354b1e32db58f3962d573",
    ("resources", 35, "ja"): "03091ad9959b6288eaf95f71fe0e5cdd675218376246b90fb3a82609ce06be53",
    ("resources", 35, "zh-cn"): "a3a6fe886a7bf7da82a05b5b7c153e04082644af30f7af81c065cc7e390347c0",
}
# Prompts are independently written for the public documents. None means the
# evidence is missing or shared. Both snapshots describe the full-life
# restartPolicy behavior asked about in the English and Chinese sidecar cases.
QUESTIONS = {
    ("en", "sidecars"): (
        ("example of a Deployment", "intentionally defined"),
        (
            ("Which code is attached to the example where the helper is intentionally defined under initContainers?", 35),
            ("Could you give me the reference that spells out why the side process stays up for the entire lifespan of the workload?", None),
            ("What identifier goes with the Deployment example containing two containers?", None),
            ("Which number identifies the passage specifying credentials for a remote backup server?", None),
        ),
    ),
    ("en", "resources"): (
        ("currently in alpha", "especially helpful"),
        (
            ("What identifier goes with the explanation that Pod-level resource limits are an alpha feature?", 32),
            ("Which code goes with the instructions that the cluster must turn on the PodLevelResources feature gate?", 35),
            ("Which identifier describes how a shared budget helps workloads made up of numerous containers?", None),
            ("Which number covers the default bandwidth for a private network tunnel?", None),
        ),
    ),
    ("ja", "sidecars"): (
        ("セカンダリーコンテナ", "ローカルWebサーバー"),
        (
            ("ローカルWebサーバーを補助に使う例の識別番号を教えてください。", 35),
            ("ウェブアプリと同居する配信役を例に挙げた説明は何番ですか？", 35),
            ("ロギングからデータ同期まで補助するという説明は何番ですか？", None),
            ("外部のバックアップ認証方式が書かれた資料は何番ですか？", None),
        ),
    ),
    ("ja", "resources"): (
        ("256MiB", "256MiB"),
        (
            ("256MiBのメモリー要求を例示する箇所は何番ですか？", 32),
            ("用語をrequestsとlimitsで統一した、メモリーrequestsの例は何番ですか？", 35),
            ("4GiBの制限を超えたときの対処を説明する箇所は何番ですか？", None),
            ("GPUの故障交換に要する時間が記載された箇所は何番ですか？", None),
        ),
    ),
    ("zh", "sidecars"): (
        ("两个容器的 Deployment", "有意定义"),
        (
            ("特意把辅助容器放到 initContainers 中的示例，登记编号是多少？", 35),
            ("解释辅助进程为什么会陪工作负载跑到结束的段落，用哪个号？", None),
            ("部署两个容器且其中一个是边车的示例，对应哪个编号？", None),
            ("请抄录写着外部备份服务器认证方式的记录编号。", None),
        ),
    ),
    ("zh", "resources"): (
        ("处于 Alpha 阶段", "如果你的集群启用了"),
        (
            ("把 Pod 级资源设置称作 alpha 特性的说明，用哪个编号？", 32),
            ("若集群已启用 PodLevelResources 特性门控即可设置资源，该记录编号是多少？", 35),
            ("解释同一 Pod 的容器怎样共用闲置资源的记录，编号是多少？", None),
            ("请抄录说明更换损坏显卡所需时间的记录编号。", None),
        ),
    ),
}


def source_url(topic, version, locale):
    return f"https://raw.githubusercontent.com/kubernetes/website/{PINS[version]}/content/{locale}/{DOCS[topic]}"


def read_pages(directory, fetch=False):
    pages = {}
    for (topic, version, locale), digest in DIGESTS.items():
        path = directory / f"{topic}-{version}-{locale}.md"
        if fetch and not path.exists():
            with urlopen(source_url(topic, version, locale), timeout=20) as response:
                path.write_bytes(response.read(200_000))
        body = path.read_bytes()
        if hashlib.sha256(body).hexdigest() != digest:
            raise ValueError(f"Unexpected source digest for {path.name}")
        pages[topic, version, locale] = body.decode()
    return pages


def prose(source):
    source = re.sub(r"\A---\n.*?\n---\n|<!--.*?-->|^\s*```[^\n]*\n.*?^\s*```[^\n]*", "", source, flags=re.S | re.M)
    source = re.sub(r'{{< glossary_tooltip text="([^"]+)"[^}]*}}', r"\1", source)
    source = re.sub(r"{{[^}]+}}|^\s*#+[^\n]*|^\s*\|[^\n]*", "", source, flags=re.M)
    source = re.sub(r"\[([^\[\]]+)\]\([^\n)]+\)", r"\1", source)
    source = re.sub(r"[`*_]", "", source)
    for paragraph in re.split(r"\n\s*\n", source):
        yield from re.split(r"(?<=[。！？!?])\s*|(?<=\.)\s+(?=[A-Z])", " ".join(paragraph.split()))


def window(source, marker, version):
    lines = [line for line in prose(source) if line]
    center = next(index for index, line in enumerate(lines) if marker in line)
    field = f"\nRecord ID: {version:04d}"
    selected = [(center, lines[center] + field)]
    size = len(selected[0][1].encode())
    for index in sorted(range(len(lines)), key=lambda i: abs(i - center)):
        if index == center:
            continue
        line = lines[index] + field
        size += len(line.encode()) + 2
        if size > 2000:
            break
        selected.append((index, line))
    return "\n\n".join(line for _, line in sorted(selected))


def cases(pages):
    unknown = {"en": "Unknown", "ja": "不明", "zh": "未知"}
    for (language, topic), (anchors, questions) in QUESTIONS.items():
        locale = "zh-cn" if language == "zh" else language
        versions = [
            {"record": topic, "revision": version, "text": window(pages[topic, version, locale], marker, version)}
            for version, marker in zip(PINS, anchors, strict=True)
        ]
        for index, (question, version) in enumerate(questions):
            sources = versions if index % 2 else list(reversed(versions))
            yield topic, {
                "record": topic, "language": language, "question": question, "sources": sources,
            }, f"{version:04d}" if version else unknown[language]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_dir", type=Path)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--allocations", action="store_true")
    parser.add_argument("--gateway", type=Path)
    parser.add_argument("--baseline-gateway", type=Path)
    args = parser.parse_args()
    if args.fetch:
        args.source_dir.mkdir(parents=True, exist_ok=True)
    samples = list(cases(read_pages(args.source_dir, fetch=args.fetch)))
    from test_context_passages import evaluate, evaluate_gateway
    if args.gateway:
        report = evaluate_gateway(args.gateway, reverse=args.reverse, baseline=args.baseline_gateway, samples=samples)
    else:
        report = evaluate(reverse=args.reverse, allocations=args.allocations, samples=samples)
    print(json.dumps(report, ensure_ascii=False))
