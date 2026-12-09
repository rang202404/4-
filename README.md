# matcha-materials-ai-test

《人工智能与大数据》课堂实践作业 4：基于 MatCha 与 AI Agent 的多模态材料表征图像识别评测。

> 本仓库只包含自编代码、聚合指标与图表；原始题库、图像、标准答案、逐题预测与模型原始回复均保留在本地 `private/`，不提交。

## 1. 实验目的

使用 MatCha 的显微图像单选题，评测一个支持图像输入的多模态模型在材料表征视觉问答（VQA）上的表现：

- 从官方 JSONL 中按固定规则筛选 10 道单图单选题；
- 按 `geometry` 外接矩形裁剪图像，保留原题英文与选项顺序；
- 使用统一提示词让模型独立答题，记录真实回答；
- 用自编 Python 程序计算正确率、有效回答率、分类正确率并绘图；
- 用人工构造的五题算例验证评分逻辑。

## 2. 数据来源

| 项目 | 内容 |
| --- | --- |
| 论文 | Lai et al., *Can Multimodal LLMs See Materials Clearly?*, Findings of EMNLP 2025, DOI 10.18653/v1/2025.findings-emnlp.235 |
| 官方代码 | https://github.com/FreedomIntelligence/MatCha（commit `fef9007`） |
| 数据集 | https://huggingface.co/datasets/FreedomIntelligence/MatCha |
| 本次题库 | `matcha_vqa_inputs.jsonl`（SHA-256 `d8038246…bd916`） |
| 图像 | `images.zip` 中按需抽取的 10 个成员，未下载 666 MB 全量 |
| 许可 | Dataset Card 为 Apache-2.0；各论文图像另有 `article_info.license` |

详细来源、镜像与不再分发声明见 [DATA_SOURCE.md](DATA_SOURCE.md)。

## 3. 方法

1. **筛选**：单图、`classification=microscopy`、JPG/PNG、有效 options/answer、有 `article_url` 与 `license`；主题限定为组织/形貌/相区/晶粒/孔隙/缺陷/结晶度；
2. **抽样**：按 `(source_id, vqa_index)` 排序后，用 `random.Random(42)` 抽 10 道，尽量不同原图；
3. **裁剪**：`geometry` 点集取外接矩形并按图像宽高裁剪；无 geometry 用全图；
4. **答题**：模型 A 使用 Kimi 网页版、模型 B 使用豆包网页版，统一提示词，单题单图上传，取第一次回答；
5. **评分**：只把单个合法选项字母判为有效回答；缺失/拒答/失败仍计入 10 题分母；
6. **验证**：独立五题人工算例 + 乱序、大小写、非法选项、重复编号、裁剪用例。

## 4. 模型信息

| 项 | 值 |
| --- | --- |
| 模型 A | Kimi 网页版（具体后端版本未披露） |
| 模型 B | 豆包网页版（具体后端版本未披露） |
| 测试日期 | 2026-12-09 |
| 图像输入 | 已确认（网页上传 PNG） |
| 联网检索 | 无法确认（提示词要求关闭，未独立核验） |
| 提示词 | 统一 P1（见 `private/ANSWER_INSTRUCTIONS.md`，未公开题目） |

## 5. 实际结果

| 模型 | 总题数 | 答对 | 有效回答 | 正确率 | 有效回答率 |
|---|---:|---:|---:|---:|---:|
| Kimi（model A） | 10 | 10 | 10 | **100.0%** | 100.0% |
| 豆包（model B） | 10 | 10 | 10 | **100.0%** | 100.0% |

![Accuracy comparison](results/accuracy_comparison.png)

![Accuracy by topic](results/topic_accuracy.png)

题库规模与主题分布见 `results/dataset_statistics.png`；逐题指标（不含标准答案）在 `results/evaluation_results.csv`，按课程隐私约定不随仓库提交。

## 6. 结果解释与局限

- 两个模型均完成 10 题，且 10 题答案完全相同；无法据此区分模型差异，也不能排除题目较易或答题过程未严格隔离；
- 两个 10/10 均来自学生转述的网页回答，未保留逐题截图，无法独立复核；
- 10 道题每题占 10 个百分点，不能据此推断模型在所有材料表征任务上的优劣；
- 答对选项不等于解释正确；本次没有保存模型解释，无法做错误原因分析；
- 题目筛选、提示词、后端版本、潜在数据污染都会影响结果，不能与原论文完整基准结果直接比较。

## 7. 自测

`python test_workflow.py` 使用独立五题人工算例验证评分：

- 模型 A：答对 2、错误 1、拒答 1、缺失 1，正确率 40%，有效回答率 60%；
- 模型 B：答对 3、错误 1、调用失败 1，正确率 60%，有效回答率 80%；
- 乱序、大小写/空格、非法选项 Z、重复编号、100×80 裁剪 30×30 全部通过。

结果见 [results/test_summary.md](results/test_summary.md)。

## 8. 复现

```powershell
$py = "D:\working area\envs\test\python.exe"   # 换成自己的解释器
python -m pip install -r requirements.txt

# 需要自行从官方渠道下载 raw_data/data/matcha_vqa_inputs.jsonl 与 images.zip
python prepare_questions.py      # 生成 private/ 题库与空白预测
# 人工用视觉模型答题并填写 private/predictions.csv
python evaluate_results.py       # 生成 metrics、图表与报告
python test_workflow.py          # 自测
```

`raw_data/` 与 `private/` 必须位于本项目同级或按脚本的相对路径放置；详细结构见 `DATA_SOURCE.md`。

## 9. AI 使用声明

- 编程 Agent（DeepSeek Harness）负责题库整理、评分程序、自测、图表与文档；\n- GitHub MCP 在当前 Agent 环境不可用，改用 SSH `git clone` 读取上游仓库（commit `fef9007`），未声称 MCP 调用成功；
- 标准答案仅在整理与评分阶段由编程 Agent 读取，未提供给答题模型；
- 模型 A（Kimi）与模型 B（豆包）的回答均由学生本人在各自网页独立操作后转述；未保留逐题截图。

## 10. 许可

自编代码与文档采用 MIT License（若课程另有要求以课程为准）。
MatCha 题库与图像版权归原作者/出版方，遵循 Apache-2.0 与各图像单独许可；本仓库不重新发布这些内容。
