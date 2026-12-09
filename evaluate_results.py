"""MatCha 十题评测：读取真实预测，计算正确率、有效回答率并绘图。

答案只在评分阶段读取；本程序不会修改 predictions.csv，也不会自动补答。
"""

from __future__ import annotations

import argparse
import csv
import re
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parent
PRIVATE = ROOT / "private"
RESULTS = ROOT / "results"
ANSWER_KEY = PRIVATE / "answer_key.csv"
PREDICTIONS = PRIVATE / "predictions.csv"
MODEL_INFO = PRIVATE / "model_info.md"
EXPECTED_QUESTIONS = 10

STATUSES = {"MISSING", "REFUSED", "INVALID", "ERROR"}
SPECIAL = {"REFUSED", "INVALID", "ERROR"}


def read_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def normalize(value: str | None) -> str:
    return (value or "").strip().upper()


def judge(prediction: str | None, correct: str, valid_options: set[str]) -> tuple[str, bool]:
    """返回 (状态, 是否答对)。

    状态：OK / REFUSED / INVALID / ERROR / MISSING；
    只有单个合法选项字母才可能答对，其余一律不计为正确，但仍计入 10 题分母。
    """
    value = normalize(prediction)
    if value == "":
        return "MISSING", False
    if value in SPECIAL:
        return value, False
    if value in valid_options:
        return "OK", value == correct
    return "INVALID", False


def load_answer_key(path: Path = ANSWER_KEY) -> dict[str, dict]:
    rows = read_csv(path)
    if len(rows) != EXPECTED_QUESTIONS:
        raise ValueError(f"答案表应有 {EXPECTED_QUESTIONS} 题，实际 {len(rows)} 题")
    key: dict[str, dict] = {}
    for row in rows:
        question_id = row["question_id"].strip()
        if question_id in key:
            raise ValueError(f"答案表题号重复：{question_id}")
        correct = normalize(row["correct_answer"])
        valid = {item.strip().upper() for item in row["valid_options"].split("|") if item.strip()}
        if correct not in valid:
            raise ValueError(f"{question_id} 的标准答案 {correct} 不在有效选项 {valid} 中")
        key[question_id] = {**row, "correct_answer": correct, "valid_set": valid}
    return key


def load_predictions(path: Path = PREDICTIONS) -> dict[str, dict]:
    rows = read_csv(path)
    seen: set[str] = set()
    predictions: dict[str, dict] = {}
    for row in rows:
        question_id = row["question_id"].strip()
        if not question_id:
            continue
        if question_id in seen:
            raise ValueError(f"预测表题号重复：{question_id}")
        seen.add(question_id)
        predictions[question_id] = row
    return predictions


def load_model_names(path: Path = MODEL_INFO) -> dict[str, str]:
    names = {"A": "Model A", "B": "Model B"}
    if not path.exists():
        return names
    text = path.read_text(encoding="utf-8")
    for line in text.splitlines():
        stripped = line.strip()
        for model, key in (("A", "模型 A"), ("B", "模型 B")):
            if stripped.startswith(key) and ("：" in stripped or ":" in stripped):
                value = re.split(r"[:：]", stripped, maxsplit=1)[-1].strip()
                if value:
                    names[model] = value
    return names


def compute_metrics(key: dict[str, dict], predictions: dict[str, dict], models=("A", "B")) -> tuple[list[dict], list[dict]]:
    """核心评分函数：接受任意题数（由 key 决定），返回总体与分类统计。"""
    unknown = set(predictions) - set(key)
    if unknown:
        raise ValueError(f"预测表存在未知题号：{sorted(unknown)}")
    missing_rows = set(key) - set(predictions)
    if missing_rows:
        raise ValueError(f"预测表缺少题号：{sorted(missing_rows)}")

    totals = {}
    per_question = []
    for question_id, item in key.items():
        record = {"question_id": question_id, "topic": item["topic"]}
        for model in models:
            column = f"model_{model}"
            prediction = predictions[question_id].get(column, "")
            status, correct = judge(prediction, item["correct_answer"], item["valid_set"])
            record[column] = normalize(prediction)
            record[f"{column}_status"] = status
            record[f"{column}_correct"] = correct
            totals.setdefault(model, Counter())[status] += 1
            if correct:
                totals[model]["correct"] += 1
            elif status == "OK":
                totals[model]["wrong"] += 1
        per_question.append(record)

    metrics = []
    for model in models:
        counts = totals.get(model, Counter())
        n_correct = counts.get("correct", 0)
        n_wrong = counts.get("wrong", 0)
        n_valid = counts.get("OK", 0)
        metrics.append(
            {
                "model": model,
                "n_total": len(key),
                "n_correct": n_correct,
                "n_wrong": n_wrong,
                "n_refused": counts.get("REFUSED", 0),
                "n_invalid": counts.get("INVALID", 0),
                "n_error": counts.get("ERROR", 0),
                "n_missing": counts.get("MISSING", 0),
                "n_valid": n_valid,
                "accuracy_percent": round(n_correct / len(key) * 100, 1),
                "coverage_percent": round(n_valid / len(key) * 100, 1),
            }
        )
    return metrics, per_question


def topic_metrics(key: dict[str, dict], per_question: list[dict], models=("A", "B")) -> list[dict]:
    buckets = defaultdict(lambda: defaultdict(Counter))
    for record in per_question:
        topic = record["topic"]
        for model in models:
            buckets[topic][model]["total"] += 1
            if record[f"model_{model}_correct"]:
                buckets[topic][model]["correct"] += 1
    rows = []
    for topic, model_data in sorted(buckets.items()):
        for model in models:
            total = model_data[model]["total"]
            correct = model_data[model]["correct"]
            rows.append(
                {
                    "topic": topic,
                    "model": model,
                    "n_total": total,
                    "n_correct": correct,
                    "accuracy_percent": round(correct / total * 100, 1) if total else 0.0,
                }
            )
    return rows


def write_outputs(metrics, per_question, topics, key, model_names):
    RESULTS.mkdir(parents=True, exist_ok=True)
    with (RESULTS / "metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(metrics[0].keys()))
        writer.writeheader()
        writer.writerows(metrics)

    with (RESULTS / "evaluation_results.csv").open("w", newline="", encoding="utf-8") as handle:
        fieldnames = ["question_id", "topic"]
        for model in ("A", "B"):
            fieldnames += [f"model_{model}", f"model_{model}_status", f"model_{model}_correct"]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(per_question)

    with (RESULTS / "topic_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["topic", "model", "n_total", "n_correct", "accuracy_percent"])
        writer.writeheader()
        writer.writerows(topics)

    with (PRIVATE / "wrong_answers.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["question_id", "topic", "correct_answer", "model_A", "model_A_status", "model_B", "model_B_status"])
        for record in per_question:
            item = key[record["question_id"]]
            writer.writerow(
                [
                    record["question_id"],
                    record["topic"],
                    item["correct_answer"],
                    record["model_A"],
                    record["model_A_status"],
                    record["model_B"],
                    record["model_B_status"],
                ]
            )
    return model_names


def plot_accuracy(metrics, model_names):
    labels = [f"{model_names[m['model']]}\n(model {m['model']})" for m in metrics]
    values = [m["accuracy_percent"] for m in metrics]
    not_tested = [m["n_valid"] == 0 and m["n_missing"] == m["n_total"] for m in metrics]
    colors = ["#B0B0B0" if flag else ("#4C78A8" if m["model"] == "A" else "#F58518") for m, flag in zip(metrics, not_tested)]
    fig, ax = plt.subplots(figsize=(6.5, 4.8))
    bars = ax.bar(labels, values, color=colors)
    for bar, metric, flag in zip(bars, metrics, not_tested):
        text = (
            "not tested\n(all missing)"
            if flag
            else f"{metric['accuracy_percent']:.1f}%\n({metric['n_correct']}/{metric['n_total']})"
        )
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2, text, ha="center", va="bottom", fontsize=9)
    ax.set_ylim(0, 115)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("MatCha 10-question sample: accuracy (single-model protocol)", fontsize=11)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(RESULTS / "accuracy_comparison.png", dpi=300)
    plt.close(fig)


def plot_topics(topics, model_names, metrics):
    active = [m["model"] for m in metrics if m["n_valid"] > 0]
    topics = [row for row in topics if row["model"] in active]
    topic_names = sorted({row["topic"] for row in topics})
    models = sorted(active)
    width = 0.8 / len(models)
    fig, ax = plt.subplots(figsize=(11, 5.5))
    for index, model in enumerate(models):
        values = []
        for topic in topic_names:
            match = next(row for row in topics if row["topic"] == topic and row["model"] == model)
            values.append(match["accuracy_percent"])
        positions = [i + index * width for i in range(len(topic_names))]
        ax.bar(positions, values, width=width, label=f"{model_names[model]} (model {model})")
    ax.set_xticks([i + width * (len(models) - 1) / 2 for i in range(len(topic_names))])
    ax.set_xticklabels([name.replace(" ", "\n") for name in topic_names], fontsize=7)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Accuracy by topic (small samples; interpret cautiously)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(RESULTS / "topic_accuracy.png", dpi=300)
    plt.close(fig)


def write_report(metrics, key, model_names, per_question):
    b_metric = next(m for m in metrics if m["model"] == "B")
    single_model = b_metric["n_missing"] == b_metric["n_total"]
    same_answers = all(row["model_A"] == row["model_B"] for row in per_question if row["model_B"])
    protocol = (
        "本次只完成模型 A（Kimi），模型 B 未测试。"
        if single_model
        else "两个模型使用同一题面、同一选项顺序与同一提示词，均完成 10 题。"
    )
    lines = [
        "# MatCha 十题评测报告",
        "",
        "## 数据与方法",
        "",
        "- 数据：MatCha（FreedomIntelligence/MatCha）官方 JSONL 与图像归档的 10 题教学子集，随机种子 42。",
        "- 题目：单图显微图像单选题，图像按 geometry 外接矩形裁剪；答案只保存在 private/。",
        f"- 协议：{protocol}",
        "",
        "## 结果",
        "",
        "| 模型 | 总题数 | 答对 | 有效回答 | 正确率 | 有效回答率 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for metric in metrics:
        lines.append(
            f"| {model_names[metric['model']]} (model {metric['model']}) | {metric['n_total']} | "
            f"{metric['n_correct']} | {metric['n_valid']} | {metric['accuracy_percent']:.1f}% | "
            f"{metric['coverage_percent']:.1f}% |"
        )
    lines += [
        "",
        "![Accuracy comparison](accuracy_comparison.png)",
        "",
        "## 协议说明与局限",
        "",
    ]
    if single_model:
        lines.append("- 本次为**单模型**测试：模型 B 未测（10 题均记为 MISSING），0% 不代表其答错，不能与模型 A 直接比较；")
    else:
        lines.append("- 两个模型均完成 10 题；回答由学生本人在各自网页独立操作后转述，未保留逐题截图。")
    if same_answers:
        lines.append("- 两个模型的 10 题答案完全相同；无法据此区分模型差异，也不能排除题目较易或答题过程未严格隔离。")
    lines += [
        "- 结果只代表这 10 道题；10 道题每题 10 个百分点，不能据此推断模型在所有材料表征任务上的优劣；",
        "- 题目筛选、提示词、后端版本、训练数据污染都会影响结果；答对选项也不代表解释正确。",
    ]
    (RESULTS / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="MatCha 十题评分")
    parser.add_argument("--answer-key", type=Path, default=ANSWER_KEY)
    parser.add_argument("--predictions", type=Path, default=PREDICTIONS)
    args = parser.parse_args()

    key = load_answer_key(args.answer_key)
    predictions = load_predictions(args.predictions)
    model_names = load_model_names()
    metrics, per_question = compute_metrics(key, predictions)
    topics = topic_metrics(key, per_question)
    plot_accuracy(metrics, model_names)
    plot_topics(topics, model_names, metrics)
    write_outputs(metrics, per_question, topics, key, model_names)
    write_report(metrics, key, model_names, per_question)

    for metric in metrics:
        print(
            f"model {metric['model']}: correct={metric['n_correct']}/{metric['n_total']} "
            f"valid={metric['n_valid']} accuracy={metric['accuracy_percent']}% "
            f"coverage={metric['coverage_percent']}%"
        )
    print("results ->", RESULTS)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
