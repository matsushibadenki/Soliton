# Soliton

当前构建使用Strata 0.2.38和Tauri 2.13.1，已通过本地真实推理和分发检查。[版本与验证范围](docs/DEPENDENCY_UPDATE_20261223.md)。

此前的0.2.20版本已通过自动迁移、全新Q2_0准备、Apple公证和Gatekeeper验证。[此前验证结果](docs/evaluation/strata-split-migration-020-20261123.json)。

0.1.11 新增了在 Apple Silicon 上通过资格验证的 LFM3-Omni-2B 实时 API，并改进了知识实验室编辑界面与偏好设置。参见[实时配置步骤](docs/LFM3_OMNI.md#qualified-realtime-setup)和[更新记录](CHANGELOG.md)。

[English](README.md) · [日本語](README.ja.md)

面向 Apple Silicon 的 Tauri 2 应用，支持本地推理、知识编辑实验及 OpenAI 辅助编辑规划。Rust 统一管理会话、历史、日志和指标。用户可从五种推理引擎中选择一种运行。

接下来优先改善引擎启动流程，让用户能比较两个版本并从回答直接定位到原文依据。[开发方向与实施顺序](docs/ROADMAP.md) · [整体架构](docs/ARCHITECTURE.md)

## 界面截图

![推理工作区](docs/images/soliton-inference.png)

![知识实验室编辑界面](docs/images/soliton-knowledge-edit.png)

![可移动和调整大小的偏好设置](docs/images/soliton-preferences.png)

## 三方讨论

在顶部打开“三方讨论”，创建议题并添加发言。选择 ChatGPT 或 Gemini，确认提示词后复制到官方聊天中发送。将回答粘贴回 Soliton，并选择对应的发言者。向另一位 AI 征询意见时可共享之前的发言，也可仅共享自己的发言以征询独立意见。

在官方聊天中使用已有账户登录。讨论记录保存在 Soliton 本地。复制提示词和在浏览器中发送是两个独立操作。此功能无需本地推理引擎或服务商 API 密钥。

## 知识实验室

通过顶部“推理 / 知识实验室”切换界面。在“编辑 / 评估 / 历史”中创建独立的LoRA／QLoRA适配器并与原始模型比较。支持英语、日语和简体中文；Rust在窗口间共享草稿、计划、任务和历史。

### 使用OpenAI创建编辑计划

1. 打开“知识实验室 → 编辑 → OpenAI编辑规划器”，先保存草稿修改。
2. 填写编辑目标和来源材料，包括用于周边知识测试的无关已确认事实。在编辑表单中选择“添加 / 修正”或“抑制回答”。
3. 在规划器输入OpenAI API密钥，或在Rust服务器环境中设置 `OPENAI_API_KEY`。桌面应用也需要在启动时继承该环境变量。此密钥与Soliton本地通信的会话API密钥不同，输入的密钥不会保存。
4. 选择支持Structured Outputs的OpenAI模型，点击“生成计划与训练数据”。初始值为 `gpt-4.1`，可用性取决于API项目权限。
5. 审核计划、风险、4–12个训练样本和6–12个独立评估问题，再点击“审核并导入草稿”。导入保留本地模型、Python和训练设置，不会直接开始训练。

规划器将输入的目标、来源材料、操作和语言发送给OpenAI，并产生API费用。本地权重、模型路径和会话不包含在请求中。请核实生成内容的来源。原始建议、来源材料及生成模型随导入草稿保存到实验报告。过期草稿导入、训练与评估问题重复、所需与禁止短语冲突会被拒绝。

### 本地训练与比较

选择包含配置、分词器和Safetensors权重的本地MLX模型文件夹，以及具备MLX-LM训练功能的Python可执行文件，均使用绝对路径。需单独准备知识实验室的训练环境；Strata随附的推理环境不等同于该训练环境。

停止推理后点击“训练并评估”，依次执行原始模型评估 → LoRA／QLoRA训练 → 重新加载已保存适配器 → 候选评估。比较目标知识、改述、间接问题和周边知识。候选全部问题及原始模型的周边知识测试均通过后，才能保留适配器。新评估默认完全匹配，可明确指定其他允许答案和问题语言，也可选择子串匹配。空答案、达到输出上限或包含禁止短语均不通过；报告保存判定原因及规则版本。请同时审核回答含义。旧报告需要按现行版本重新运行后才能再次保留。

“抑制回答”训练拒绝回答，不能证明知识已彻底删除。原始权重保持完整，实验配置、适配器和报告保存在状态文件旁的 `.soliton-knowledge/<实验ID>/`。“保留”记录通过的候选，不会自动应用到普通推理引擎。GGUF训练、自动编辑、ROME／MEMIT、真正的遗忘和权重热图尚未实现。

### 验证状态

- 🟢 [Done] 本地训练、比较、取消、历史和报告导出；真实Gemma 2 2B 4bit的小规模添加／抑制测试，各通过3个候选检查。
- 🟢 [Done] OpenAI规划界面、结构化响应解析、来源与建议保存、草稿版本检查；11个相关Rust测试、前端构建和Tauri编译检查通过，本地HTTP夹具覆盖成功与认证错误响应。
- ⭕️ [Pending] 开发环境未配置API密钥，真实OpenAI生成验证待完成。小规模本地测试不能保证广泛编辑质量或彻底遗忘。

[详细流程、限制与数据流](docs/KNOWLEDGE_LAB.md) · [路线图](docs/ROADMAP.md)

## 切换引擎

如果无法启动，请查看引擎设置中的诊断提示。点击「定位到设置项」，修改后离开输入框即可保存并重新检查。在原路径恢复文件后请点击「重新检查」。启动时仍需加载模型并通过引擎自身的验证。

在「偏好设置 → 引擎 → 推理引擎」可选择Strata（内置文本推理）、vLLM-Apple（单独配置的文本推理）、LFM3-Omni（媒体与语音）、MLX SSD（已验证文本配置的持久前缀缓存）或 Photon-apple（实验性文档阅读）。切换会先停止当前受管引擎和子进程，再保存选择；请随后点击「启动」。会话生成、API响应或模型准备期间禁止切换。受管引擎不会同时驻留。独立手动启动的进程不受Soliton管理，请预先停止。

在桌面版的本地模型窗口输入 Hugging Face 仓库或文件网址，点击「下载」左侧的放大镜，即可在下载权重前检查兼容性。选择本地文件时也使用同一套规则。候选引擎依据模型元数据和已配置的后端加载器确定，启动时还会检查本地文件及所需的验证记录。

**如何选择引擎。** 使用发行版运行受支持的本地文本模型时，优先选择Strata。单独准备的MLX模型适合vLLM-Apple / MLX LM，语音和媒体使用LFM3-Omni。需要在引擎重启后复用提示计算结果时，可以选择MLX SSD。如果在相同上下文和内存预算下验证了实际对话收益和重启恢复能力，我们计划将持久缓存整合为MLX选项。在偏好设置的“执行配置”中选择模型和用途，或从本地模型列表选择文件，即可查看准备步骤和实测配置上限。引擎仍由用户手动切换，启动引擎或Realtime会话时会检查本机配置及所需验证记录。

vLLM-Apple需要配置根目录中的`vLLM-apple/`、Python绝对路径、现有本地模型目录的绝对路径、MLX LM或vLLM-Metal，以及后端可执行文件的绝对路径。请先在vLLM-Apple准备兼容环境。Strata发行包包含Python和运行依赖；vLLM-Apple仍使用独立的兼容环境。可在本地模型窗口通过Hugging Face网址下载文件，随后单独检查引擎兼容性。移动虚拟环境后，可执行文件可能仍引用旧路径，必要时请修复或重建。MLX使用`default_model`，vLLM-Metal使用指定模型路径。仅在daemon报告`inference_ready`后启用聊天。

共用会话、历史、日志、内存历史和请求指标；新请求记录所用引擎。切换后会话作为新提示发送，不传递KV缓存。上下文、role和tools支持依模型而定。转发OpenAI API；仅Strata显示Anthropic `/v1/messages`，不为vLLM-Apple转换协议。

产品更名为Soliton，bundle ID为`dev.soliton.desktop`。新存储文件不存在时读取旧`dev.strata.studio/studio.json`，后续保存到新目录，保留原文件。独立服务器保留`.studio-state.json`及`STUDIO_*`环境变量。工作目录与引擎名称不变。

执行`npm run build`和`cargo build -p studio-server`后，可用`npm run test:engines`在18080端口进行协议fixture浏览器测试，无需模型或GPU。可通过`PLAYWRIGHT_CHROMIUM_EXECUTABLE`指定浏览器。真实模型质量、内存峰值和长期性能需另行验证。

Soliton 仓库统一管理 [vLLM-Apple 控制器](vLLM-apple/)及已有评测记录。Python 环境和所选后端需单独准备。

## 启动

```sh
npm ci
npm run desktop
```

桌面应用自动启动`127.0.0.1:8080`上的API服务。不要同时运行独立服务器。

浏览器或无界面模式：

```sh
npm run build
cargo run -p studio-server --release
```

打开`http://127.0.0.1:8080`。

## 连接Strata

开发时使用本仓库内的 [Strata-apple 源码](Strata-apple/)。详见[分发版本固定方式](docs/UPSTREAM_COMPATIBILITY.md#strata-source-integration--2026-12-15)。

打开应用标志 →“偏好设置…”→“引擎”，填写Strata目录、已安装依赖的Python 3.10+解释器绝对路径，以及Strata安装生成的`strata-*.json`，然后点击“启动”。首次启动会检测Strata目录中的`.venv/bin/python`和现有配置。

选择“测试引擎”可在没有模型时验证API。模拟引擎的输出和日志速度不代表真实推理性能。

真实推理需要Metal可执行文件、模型文件和分词器。请参考[Strata Mac指南](Strata-apple/docs/MAC.md)。偏好设置中“引擎”选项卡的下载图标可打开连接检查、配置选择和模型准备。确认容量、勾选下载选项并点击“准备模型”后才会开始下载。准备过程使用独立`.venv`，支持日志、停止和完成后自动应用配置，不会自动启动推理引擎。Studio不会自动下载大型模型。在32GiB开发Mac上，保留Strata默认SSD专家流式加载和内存保护。

Apple Silicon上会根据物理内存自动设置上下文与提示词缓冲区，并在模型准备、重新准备后以及启动前重新应用，保留已有的更小上限。32 GiB使用8K上下文、64个token的处理单元。参见[Mac内存策略](docs/MAC_MEMORY.md)。 偏好设置 → 引擎中可查看自动值和已应用值，选择“手动”可修改上下文、处理批量与macOS保留内存。运行时也可点击“应用并重启”，一次完成停止、保存和启动。“应用”用于停止状态下保存。重新准备后仍会保留。 引擎选项卡还实时显示Mac整体的已用与可用内存及更改前后的差值，包含可回收缓存和其他应用的影响。 内存趋势图可切换2、5、10分钟，对比Mac整体与Strata进程，并标记设置应用、启停及推理区间。聊天时持续记录，退出应用后清空。

点击应用标志可打开“关于、偏好设置、退出”。顶部的文件、编辑、视图和帮助菜单支持JSON对话导出、文本编辑和视图切换。偏好设置包含“通用（语言）、引擎、API”三个选项卡；通过顶部“推理 / 知识实验室”切换界面，在“推理”内使用底部“聊天／日志”选项卡。`⌘,`打开偏好设置，`⌘N`新建对话，`⌘1`／`⌘2`切换聊天／日志。

路径字段保留原生文件夹和文件选择器。Rust拥有配置、会话和生成中的文本，配置和会话在重启后保留。工作区标签页的顺序和选择也会保存，未发送文本属于临时界面交互状态。对话导出使用原生保存对话框选择位置。

## 本地模型发现

打开“偏好设置 → 引擎 → 本地模型”（文件夹搜索图标）会自动扫描，也可从“准备模型”窗口打开。搜索 Strata 默认位置、LM Studio、Unsloth Studio、Ollama 和自定义文件夹，同时读取已修改的模型目录、Unsloth HF 缓存设置与历史、`HF_HOME`／`HF_HUB_CACHE` 及 `OLLAMA_MODELS`。

自定义目录可通过路径或 Mac 原生文件夹选择器添加，最多保存32个。移除搜索位置不会删除文件。列表显示来源、路径、大小和格式，可按来源及名称筛选。Ollama 的无扩展名 GGUF 从 manifest 恢复模型名；HF 符号链接和相同物理文件会去重。

检测不保证推理兼容性，不验证架构、量化及分片完整性；加载仍需兼容的 Strata 配置。扫描本身不会修改模型。会显示不存在、不可读及达到限制的目录。上限为10万个条目、2,000个模型文件、16层深度和15秒遍历预算；大型目录请指定更具体的子目录。`GET /studio/models`需要认证，`?refresh=true`强制重新扫描，普通结果缓存30秒。`npm run test:models`验证界面；Rust 测试覆盖五类来源、配置覆盖、重复和循环链接及旧设置兼容性。来源链接见[英文README](README.md#local-model-discovery)。

## 选择并复用模型

在列表中选择模型，检查后点击“在 Strata 中使用”。若已有引用该文件的可用 Strata 配置，会直接应用配置；否则可准备当前 Metal 支持的 Qwen3.8-Flash-Next GSQ-RCO Q2_0、IQ3_XXS、IQ3_S，以及 Unsloth UD-Q4_K_XL、UD-Q5_K_XL、UD-Q6_K_XL。需要上游文件名和完整分片集合。

准备前检查架构、分片编号与数量、张量重复/缺失及文件边界，拒绝缺片、损坏或不支持的模型。通过链接复用原文件，不重新下载模型权重，也不修改其他应用的模型和完成标记。可能仍需获取工具/Python依赖、构建引擎并为派生模型包腾出空间；禁用可选 MTP 权重下载。支持日志、取消和成功后自动应用配置；失败不会转为下载模型。引擎通过“启动”按钮运行。`npm run test:reuse`和 Rust 测试验证复用流程、源文件不变和下载拦截；尚未验证大型真实模型的构建与推理。

## API与构建

如需逐字引用上一条用户消息，在单个非流式文本对话请求中加入 `"soliton_output_validation":{"quote_previous_user":true,"retry_once":true,"retry_language":"zh-CN"}`。原文须为不超过4,096个UTF-8字节的非空单行。API 会核对原文及其首尾空白，重试一次后仍无法复现时返回 HTTP 422。

复制偏好设置中“API”选项卡的会话密钥，使用`Authorization: Bearer`或`x-api-key`。OpenAI端点为`/v1/chat/completions`，Anthropic端点为`/v1/messages`。密钥在重启后更新。

```sh
npm run desktop:build -- --bundles app --no-sign
```

`npm run desktop:dmg` 会生成 DMG、校验文件和 `.dmg.runtime.json`。报告记录内置 Strata 的修订版本、引擎和归档的 SHA-256、兼容性检查和重新解包后的 Python 测试结果。检查失败时会停止创建 DMG。

Release构建面向Apple Silicon。发布签名与公证需要Apple开发者凭据。

更多内容见[English README](README.md)、[架构](docs/ARCHITECTURE.md)和[路线图](docs/ROADMAP.md)。

对话自动保存。点击历史图标可搜索并继续对话；新建对话会保留原对话。删除前需确认，可通过文件菜单将当前对话导出为JSON。

偏好设置 → 通用中可设置对话及输入框的文字大小（12–32px），并切换浅色或深色模式。设置会自动保存，重启后保留。

展开回答的推理/工具调用及计量行，可查看推理文本、工具参数、单次请求延迟和上游报告的token数及速度。偏好设置 → API显示最近100条请求的计量；缺失值显示—。参见[推理与计量](docs/INFERENCE.md)。

底部标签页支持拖动、左右按钮及 Alt+←/→ 排序。点击向外箭头可将聊天／日志组浮动到独立窗口，点击停靠按钮或关闭浮动窗口即可返回。顺序和选中标签页由 Rust 共享并保存。参见[工作区操作](docs/WORKSPACE.md)。

停靠布局图标可将聊天和日志拆分为左右或上下独立组，或重新合并。也可将标签页拖到边缘／中央目标操作，调整分隔线并分别浮动各组。拆分布局在重启后恢复，窄窗口中自动纵向显示。浮动标签页可直接拖放到主工作区或另一个浮动窗口。边缘拆分，中央合并；保留目标窗口并自动关闭空的来源窗口。

## 推理测量

配置现有模型后，运行 `npm run benchmark:inference -- --start --output /tmp/strata-benchmark.json`，使用逐渐加长的合成检索输入，记录引擎报告的token数、耗时及Mac／引擎内存采样。不会下载模型或修改对话、设置；脚本启动的引擎会在结束时停止。参见[测量方法与限制](docs/BENCHMARKS.md)。

已适配Strata 0.2.1系列的 `9de04cd4`（源码版本0.1.46.3）。参见[兼容性与验证范围](docs/UPSTREAM_COMPATIBILITY.md)。

[vLLM-Apple证据验证与真实模型测试](docs/VLLM_APPLE.md)。

当前Gemma 2 2B已通过既有identity-bound证据机制，在Soliton.app中验证真实推理。具体环境及七天证据更新流程请参见上述文档。

当前Strata源码为0.2.9，Tauri为2.12.5。参见[依赖更新与验证范围](docs/DEPENDENCY_UPDATE_20261026.md)。已通过临时配置的认证真实推理，保存配置的旧路径迁移仍待处理。

最新更新：[2026-10-26依赖迁移与真实推理验证范围](docs/DEPENDENCY_UPDATE_20261026.md)。

最新依赖更新：[2026-10-29版本、兼容性修复及验证范围](docs/DEPENDENCY_UPDATE_20261029.md)。

## Gemma 3文本推理（MLX）

外部vLLM-Apple引擎已增加`gemma3_text`结构识别。开发Mac上的`google/gemma-3-1b-it`与MLX-LM 0.32.0通过了上下文512、并发1的验证。在偏好设置 → 引擎选择vLLM-Apple／MLX LM，指定下载的本地模型目录和匹配的验证证据JSON，然后诊断并启动。本次简短聊天在偏好设置 → API中将输出令牌上限设为64。其他Mac或实现更新后需要重新生成相应证据。参见[部署与验证记录](docs/DEPLOYMENT.ja.md)。


## 在内置Strata中使用Gemma 3 1B

Apple Silicon发行版中，在本地模型界面选择已下载的`google/gemma-3-1b-it/model.safetensors`，点击“在Strata中使用”。内置Python将其转换为F16 GGUF，并通过Strata选项中的专用llama.cpp Metal后端运行，无需MLX、系统Python或开发工具。原始权重保持不变，转换需至少2.5 GB可用空间。支持范围为Gemma 3 1B文本结构、2048上下文和单并发。此路径与Strata的Qwen内核分开，不包含图像输入和其他Gemma规模。参见[部署与验证记录](docs/DEPLOYMENT.ja.md)。


使用`npm run check:distribution -- --smoke`执行本机分发检查，使用`npm run package:validation`生成并验证ZIP。参见[三语言独立Mac验证步骤](docs/CLEAN_MAC_VALIDATION.md)。另一台Mac的实测仍待进行。

最新更新：[2026-11-02依赖、分发提交固定及真实推理验证](docs/DEPENDENCY_UPDATE_20261102.md)。


偏好设置 → 引擎中可选用 **MLX SSD**。Rust管理启动和停止，并验证与当前配置绑定的独立30分钟资格记录。已验证的Gemma 2 2B配置仅支持文本，输入与输出合计512 token、输出最多128 token、单请求并发。参阅[配置、资格验证与限制](docs/SSD_PREFIX_CACHE.md#managed-soliton-engine-and-requalification)。

MLX SSD现需使用绑定卷标识的v2资格记录；v1记录不会自动升级，须重新完成30分钟资格验证。参阅[绑定方式与重新验证](docs/SSD_PREFIX_CACHE.md#volume-bound-qualification-v2--2026-11-08)。

MLX SSD偏好设置还可查看存储用量，并在停止引擎后整理至容量上限的75%；未知文件受到保护。

## Apple 芯片上的 Kapitsa

[Kapitsa 源码](kapitsa-apple/)由 Soliton 仓库统一管理。使用 CMake 3.24 或更高版本和 macOS SDK，可在 Soliton 根目录构建命令行工具。

```sh
cmake -S kapitsa-apple -B kapitsa-apple/build -DCMAKE_BUILD_TYPE=Release
cmake --build kapitsa-apple/build --target kapitsa
kapitsa-apple/build/kapitsa --version
```

原生测试和 SDK 的用法见[构建与验证指南](kapitsa-apple/CONTRIBUTING.md)。

## 许可证

| 组件 | 许可证及适用范围 |
| --- | --- |
| Strata | Strata 自身代码使用 MIT。复制全部代码或实质性部分时应保留版权声明和许可声明。内置依赖遵循各自的条款。[许可证](Strata-apple/LICENSE) · [第三方署名](Strata-apple/docs/HOW_IT_WORKS.md#credits) |
| Kapitsa | Apache-2.0。再分发须提供许可证和适用的声明，并在已修改文件中明确标注修改。[许可证](kapitsa-apple/LICENSE) · [第三方声明](kapitsa-apple/THIRD_PARTY_NOTICES) |
| vLLM-Apple | 控制器没有项目级许可证文件。单独安装的上游推理引擎采用 Apache-2.0。[控制器来源](https://github.com/matsushibadenki/vLLM-apple) · [vLLM](https://github.com/vllm-project/vllm/blob/main/LICENSE) · [vLLM-Metal](https://github.com/vllm-project/vllm-metal/blob/main/LICENSE) |
| MLX SSD 与使用 MLX 的配置 | Apple 的 MLX 和 MLX-LM 采用 MIT。连接和缓存管理代码属于 Soliton 源码。[MLX](https://github.com/ml-explore/mlx/blob/main/LICENSE) · [MLX-LM](https://github.com/ml-explore/mlx-lm/blob/main/LICENSE) |
| 原生 GGUF 与 LFM3-Omni | llama.cpp 推理运行时采用 MIT。官方 LFM3-Omni GGUF 和投影器适用 LFM Open License v1.0，其中规定了再分发条件和商业使用的收入限制。[llama.cpp](https://github.com/ggml-org/llama.cpp/blob/master/LICENSE) · [模型和投影器条款](https://huggingface.co/LiquidAI/LFM3-Omni-2B-GGUF/blob/main/LICENSE) |
| Photon-apple | Soliton 独立实现的 PHOTON 代码和检查点没有单独的许可证文件。作为研究参考的 PHOTON Rebuilt 采用其自身的非商业、免收费条款。[Photon-apple](Photon-apple/) · [PHOTON Rebuilt 条款](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/blob/main/LICENSE) |
| Soliton | 本仓库没有项目级许可证文件。收录的组件遵循各自的条款。 |

macOS 应用包含 Strata 及其内置依赖的声明、Gemma 运行程序的 llama.cpp 许可证，以及 Photon-apple 的实验性阅读资源。前端依赖和字体声明位于 `Soliton.app/Contents/Resources/third-party`。请核对另行获取的模型、分词器和投影器所适用的发布方条款。
