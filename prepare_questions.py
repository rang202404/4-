"""MatCha 题库整理：从官方 JSONL 中筛选 10 道显微图像单选题。

设计原则：
- 只筛选单图、JPG/PNG、microscopy、选项与答案有效的题目；
- 固定随机种子 42，按排序后的候选抽样，题目与图片尽量不重复；
- 标准答案只写入 private/，题目卡不包含答案；
- 不修改 raw_data 原始文件，不自动回答 predictions.csv。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from remotezip import RemoteZip

ROOT = Path(__file__).resolve().parent
LAB = ROOT.parent
DATA_DIR = LAB / "raw_data" / "data"
JSONL = DATA_DIR / "matcha_vqa_inputs.jsonl"
ZIP_URL = "https://hf-mirror.com/datasets/FreedomIntelligence/MatCha/resolve/main/data/images.zip"

PRIVATE = ROOT / "private"
QUESTIONS = PRIVATE / "questions"
RESULTS = ROOT / "results"
SEED = 42

ALLOWED_TOPICS = {
    "Surface Microstructure Assessment",
    "Image Content Analysis",
    "Phase Analysis",
    "Material Morphology and Composition Uniformity Assessment",
    "Grain/Pore Size Classification",
    "Defect Type Classification",
    "Material Classification",
    "Crystallinity Classification",
}
ALLOWED_SUFFIX = (".jpg", ".jpeg", ".png")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_records(path: Path) -> tuple[list[dict], int]:
    """逐行解析 JSONL，返回记录与错误行数。"""
    records: list[dict] = []
    errors = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            errors += 1
    return records, errors


def geometry_bbox(geometry, width: int, height: int):
    """把 geometry 点集转换为外接矩形；None 表示全图。"""
    if not geometry:
        return (0, 0, width, height)
    xs, ys = [], []
    for point in geometry:
        if not isinstance(point, dict):
            return None
        try:
            xs.append(float(point["x"]))
            ys.append(float(point["y"]))
        except (KeyError, TypeError, ValueError):
            return None
    if len(xs) < 2:
        return None
    x1 = max(0, min(xs))
    x2 = min(width, max(xs))
    y1 = max(0, min(ys))
    y2 = min(height, max(ys))
    if x2 <= x1 or y2 <= y1:
        return None
    return (int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2)))


def has_embedded_options(question: str, options: dict) -> bool:
    return all(re.search(rf"\({letter}\)", question, re.IGNORECASE) for letter in options)


def collect_candidates(records: list[dict], zip_names: set[str]):
    candidates = []
    excluded = Counter()
    for record in records:
        images = record.get("images") or []
        if len(images) != 1:
            excluded["multi_or_zero_image"] += 1
            continue
        image = images[0]
        if image.get("classification") != "microscopy":
            excluded["not_microscopy"] += 1
            continue
        image_path = image.get("image_path", "")
        if not image_path.lower().endswith(ALLOWED_SUFFIX):
            excluded["not_jpg_png"] += 1
            continue
        member = f"images/{image_path}"
        if member not in zip_names:
            excluded["missing_in_zip"] += 1
            continue

        article = record.get("article_info") or {}
        if not (article.get("article_url") and article.get("license")):
            excluded["no_article_license"] += 1
            continue

        chosen_for_image = False
        for index, vqa in enumerate(record.get("vqa") or []):
            options = vqa.get("options")
            answer = vqa.get("answer")
            if vqa.get("topic") not in ALLOWED_TOPICS:
                excluded["topic_not_allowed"] += 1
                continue
            if not isinstance(options, dict) or len(options) < 2 or answer not in options:
                excluded["invalid_options"] += 1
                continue
            if not (vqa.get("question") or "").strip():
                excluded["empty_question"] += 1
                continue
            if chosen_for_image:
                excluded["duplicate_image"] += 1
                continue
            candidates.append(
                {
                    "source_id": record.get("id", ""),
                    "vqa_index": index,
                    "topic": vqa["topic"],
                    "question": vqa["question"],
                    "options": options,
                    "answer": answer,
                    "image_path": image_path,
                    "geometry": image.get("geometry"),
                    "article": record.get("article_info") or {},
                }
            )
            chosen_for_image = True
    return candidates, excluded


def select_questions(candidates: list[dict], count: int = 10):
    ordered = sorted(candidates, key=lambda item: (item["source_id"], item["vqa_index"]))
    rng = random.Random(SEED)
    if len(ordered) < count:
        raise RuntimeError(f"候选不足：{len(ordered)} < {count}")
    return rng.sample(ordered, count)


def load_image(zip_handle: RemoteZip, image_path: str) -> Image.Image:
    with zip_handle.open(f"images/{image_path}") as handle:
        data = handle.read()
    image = Image.open(io.BytesIO(data))
    image.load()
    return image


def crop_image(image: Image.Image, geometry):
    bbox = geometry_bbox(geometry, image.width, image.height)
    if bbox is None:
        raise ValueError("无效 geometry")
    return image.crop(bbox), bbox


def question_markdown(question_id: str, item: dict) -> str:
    lines = [f"# {question_id}", "", item["question"].strip()]
    if not has_embedded_options(item["question"], item["options"]):
        lines += ["", "Options:"]
        for letter in sorted(item["options"]):
            lines.append(f"{letter}. {item['options'][letter]}")
    lines.append("")
    return "\n".join(lines)


def write_dataset_statistics(records: list[dict], output_dir: Path):
    topics = Counter()
    classes = Counter()
    n_vqa = 0
    for record in records:
        for vqa in record.get("vqa") or []:
            n_vqa += 1
            topics[vqa.get("topic")] += 1
        for image in record.get("images") or []:
            classes[image.get("classification")] += 1

    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "dataset_statistics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["category", "name", "count"])
        writer.writerow(["summary", "records", len(records)])
        writer.writerow(["summary", "questions", n_vqa])
        for name, count in topics.most_common():
            writer.writerow(["topic", name, count])
        for name, count in classes.most_common():
            writer.writerow(["image_class", name, count])

    top = topics.most_common(12)
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh([name for name, _ in reversed(top)], [count for _, count in reversed(top)], color="#4C78A8")
    ax.set_xlabel("question count")
    ax.set_title("MatCha questions by topic (top 12)")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(output_dir / "dataset_statistics.png", dpi=300)
    plt.close(fig)
    return {"records": len(records), "questions": n_vqa}


def main() -> int:
    parser = argparse.ArgumentParser(description="准备 MatCha 十题教学子集")
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--force", action="store_true", help="已有非空预测时仍重新抽样")
    args = parser.parse_args()

    if not JSONL.exists():
        raise FileNotFoundError(f"缺少 JSONL：{JSONL}")
    predictions = PRIVATE / "predictions.csv"
    if predictions.exists():
        with predictions.open("r", encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        if any((row.get("model_A") or row.get("model_B")) for row in rows) and not args.force:
            raise SystemExit("预测文件已有真实回答，默认不覆盖；如确需重抽请加 --force。")

    records, parse_errors = load_records(JSONL)
    print(f"记录 {len(records)} 条，解析错误 {parse_errors} 行")

    with RemoteZip(ZIP_URL) as zip_handle:
        zip_names = set(zip_handle.namelist())
        candidates, excluded = collect_candidates(records, zip_names)
        print(f"候选 {len(candidates)} 道；排除统计：{dict(excluded)}")
        selected = select_questions(candidates, args.count)

        QUESTIONS.mkdir(parents=True, exist_ok=True)
        answer_rows = []
        for number, item in enumerate(selected, start=1):
            question_id = f"Q{number:02d}"
            target_dir = QUESTIONS / question_id
            target_dir.mkdir(parents=True, exist_ok=True)
            image = load_image(zip_handle, item["image_path"])
            cropped, bbox = crop_image(image, item["geometry"])
            cropped.convert("RGB").save(target_dir / "image.png")
            (target_dir / "question.md").write_text(
                question_markdown(question_id, item), encoding="utf-8"
            )
            article = item["article"]
            answer_rows.append(
                {
                    "question_id": question_id,
                    "source_id": item["source_id"],
                    "vqa_index": item["vqa_index"],
                    "topic": item["topic"],
                    "correct_answer": item["answer"],
                    "valid_options": "|".join(sorted(item["options"])),
                    "source_image": item["image_path"],
                    "article_url": article.get("article_url", ""),
                    "license": article.get("license", ""),
                }
            )
            print(f"{question_id} <- {item['source_id']} vqa={item['vqa_index']} bbox={bbox} size={cropped.size}")

    with (PRIVATE / "answer_key.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(answer_rows[0].keys()))
        writer.writeheader()
        writer.writerows(answer_rows)

    if not predictions.exists():
        with predictions.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["question_id", "model_A", "model_B"])
            for number in range(1, args.count + 1):
                writer.writerow([f"Q{number:02d}", "", ""])

    stats = write_dataset_statistics(records, RESULTS)
    log_lines = [
        "# 选题记录",
        "",
        f"- 数据文件：`raw_data/data/matcha_vqa_inputs.jsonl`",
        f"- JSONL SHA-256：`{sha256_file(JSONL)}`",
        f"- 图像归档：{ZIP_URL}",
        f"- 随机种子：{SEED}",
        f"- 记录数：{stats['records']}；题目数：{stats['questions']}",
        f"- 候选题数：{len(candidates)}；实际选取：{len(selected)}",
        "",
        "## 筛选条件",
        "",
        "- 单图、`classification=microscopy`、JPG/JPEG/PNG、geometry 有效（或为空取全图）；",
        "- 单选题，答案属于 options；每个原图只取一道题；",
        "- 主题限定为组织/形貌/相区/晶粒/孔隙/缺陷/结晶度等显微表征类别。",
        "",
        "## 排除统计",
        "",
        "\n".join(f"- {key}: {value}" for key, value in sorted(excluded.items())),
        "",
        "## 选中题目",
        "",
        "| 教学编号 | 原始 ID | vqa | 主题 | 原图 |",
        "|---|---|---|---|---|",
    ]
    for row in answer_rows:
        log_lines.append(
            f"| {row['question_id']} | {row['source_id']} | {row['vqa_index']} | {row['topic']} | {row['source_image']} |"
        )
    (PRIVATE / "selection_log.md").write_text("\n".join(log_lines) + "\n", encoding="utf-8")

    model_info = PRIVATE / "model_info.md"
    if not model_info.exists():
        model_info.write_text(
            "# 模型信息\n\n模型 A：\n模型 B：\n测试日期：\n图像输入功能：已确认 / 未确认\n"
            "联网检索：关闭 / 无法确认\n记忆或项目文件访问：关闭 / 无法确认\n提示词版本：P1\n",
            encoding="utf-8",
        )

    print(f"\n完成：{len(selected)} 题 -> {QUESTIONS}")
    print(f"答案：{PRIVATE / 'answer_key.csv'}")
    print(f"空白预测：{predictions}")
    print(f"统计：{RESULTS / 'dataset_statistics.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
