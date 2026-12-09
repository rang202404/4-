# 数据与许可说明

## 1. 上游资源

| 项目 | 地址 / 标识 |
| --- | --- |
| 论文 | Lai et al., *Can Multimodal LLMs See Materials Clearly? A Multimodal Benchmark on Materials Characterization*, Findings of EMNLP 2025. DOI: 10.18653/v1/2025.findings-emnlp.235 |
| 官方代码 | https://github.com/FreedomIntelligence/MatCha |
| 本次克隆 commit | `fef900719ae08b7cdbd2df90b35331b3649f88d6` |
| 数据集 | https://huggingface.co/datasets/FreedomIntelligence/MatCha |
| 题库文件 | `data/matcha_vqa_inputs.jsonl`，1.26 MB |
| 图像归档 | `data/images.zip`，约 666 MB |
| 数据许可 | Dataset Card 标注 Apache-2.0；部分论文图像另有 `article_info.license` |

## 2. 实际获取方式（如实记录）

- `huggingface.co` 在本机连接失败；改用官方镜像域名 `hf-mirror.com` 下载同一份文件。
- 题库：`raw_data/data/matcha_vqa_inputs.jsonl`，SHA-256：
  `d80382468646ab7d58ef638780754f5a602e6a2c2a98c0564dfd260ae89bd916`
- 图像：未下载 666 MB 全量 ZIP，而是用 HTTP Range 读取 ZIP 中央目录，仅抽取所选 10 道题对应的图像成员；
  图像版权归原论文/出版方所有，**不在本仓库重新发布**。
- 下载日期：2026-12-09。

## 3. 本实验使用的子集

- 只保留单图、`classification = microscopy`、JPG/JPEG/PNG 的单选题；
- 主题限定为组织、形貌、相区、晶粒/孔隙、缺陷、结晶度等显微表征类别；
- 随机种子 42，从排序后的候选里抽取 10 道，尽量不同原图；
- 原题英文文本与选项顺序不改；`geometry` 仅取外接矩形裁剪，不拉伸；
- 标准答案、原题映射、原图只保存在本地 `private/`，不进入 Git。

## 4. 不再分发声明

- 本仓库不包含 MatCha 原始 JSONL、images.zip、裁剪图、标准答案、逐题预测或模型原始回复；
- 公开内容仅限自编代码、聚合指标、聚合图表、自测结果与说明；
- 原图与完整题库的使用需遵守 Apache-2.0 与各论文图像的单独许可；商用或再分发前请自行核实。
