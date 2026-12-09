"""评分与裁剪逻辑自测：使用人工构造数据，不代表真实模型结果。"""

from __future__ import annotations

import csv
import tempfile
from pathlib import Path

from PIL import Image

from evaluate_results import compute_metrics, judge, load_predictions
from prepare_questions import crop_image, geometry_bbox

OUT = Path(__file__).resolve().parent / "results" / "test_summary.md"


def make_key():
    cases = {
        "T01": ("A", {"A", "B", "C", "D"}),
        "T02": ("B", {"A", "B", "C", "D"}),
        "T03": ("C", {"A", "B", "C", "D"}),
        "T04": ("D", {"A", "B", "C", "D"}),
        "T05": ("A", {"A", "B", "C", "D"}),
    }
    key = {}
    for qid, (answer, valid) in cases.items():
        key[qid] = {
            "question_id": qid,
            "topic": "synthetic",
            "correct_answer": answer,
            "valid_set": valid,
        }
    return key


def make_predictions(a="A", b="B"):
    values = {
        "T01": ("A", "B"),
        "T02": ("B", "B"),
        "T03": ("D", "C"),
        "T04": ("REFUSED", "D"),
        "T05": ("", "ERROR"),
    }
    return {qid: {"question_id": qid, "model_A": va, "model_B": vb} for qid, (va, vb) in values.items()}


def main() -> int:
    key = make_key()
    predictions = make_predictions()
    metrics, per_question = compute_metrics(key, predictions)
    by_model = {row["model"]: row for row in metrics}

    expected = {
        "A": {"n_correct": 2, "n_wrong": 1, "n_refused": 1, "n_missing": 1, "n_valid": 3, "accuracy_percent": 40.0, "coverage_percent": 60.0},
        "B": {"n_correct": 3, "n_wrong": 1, "n_error": 1, "n_valid": 4, "accuracy_percent": 60.0, "coverage_percent": 80.0},
    }
    for model, want in expected.items():
        for field, value in want.items():
            actual = by_model[model][field]
            assert actual == value, f"{model} {field}: {actual} != {value}"

    # 顺序打乱不改变结果
    shuffled = dict(reversed(list(predictions.items())))
    metrics_shuffled, _ = compute_metrics(key, shuffled)
    assert metrics_shuffled == metrics

    # 小写与首尾空格规范化
    normalized = {
        qid: {
            "question_id": qid,
            "model_A": f"  {row['model_A'].lower()}  " if row["model_A"] else "",
            "model_B": f"  {row['model_B'].lower()}  " if row["model_B"] else "",
        }
        for qid, row in predictions.items()
    }
    metrics_normalized, _ = compute_metrics(key, normalized)
    assert metrics_normalized == metrics

    # 非法字母 Z 记为 INVALID，且不计正确
    status, correct = judge("Z", "A", {"A", "B", "C", "D"})
    assert status == "INVALID" and correct is False

    # 重复编号报错
    with tempfile.TemporaryDirectory() as tmp:
        duplicate = Path(tmp) / "dup.csv"
        duplicate.write_text(
            "question_id,model_A,model_B\nT01,A,B\nT01,B,A\n", encoding="utf-8"
        )
        try:
            load_predictions(duplicate)
        except ValueError as exc:
            assert "重复" in str(exc)
        else:
            raise AssertionError("重复编号未报错")

    # geometry 裁剪：100x80 图像，(10,20)-(40,50) -> 30x30
    image = Image.new("RGB", (100, 80), "white")
    geometry = [{"x": 10, "y": 20}, {"x": 40, "y": 50}]
    assert geometry_bbox(geometry, 100, 80) == (10, 20, 40, 50)
    cropped, bbox = crop_image(image, geometry)
    assert cropped.size == (30, 30) and bbox == (10, 20, 40, 50)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# 自测摘要（人工算例，不是真实模型结果）",
        "",
        "## 五题评分算例",
        "",
        "| 模型 | 答对 | 普通错误 | 拒答 | 缺失 | 调用失败 | 有效回答 | 正确率 | 有效回答率 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for model in ("A", "B"):
        m = by_model[model]
        lines.append(
            f"| {model} | {m['n_correct']} | {m['n_wrong']} | {m['n_refused']} | {m['n_missing']} | "
            f"{m['n_error']} | {m['n_valid']} | {m['accuracy_percent']:.0f}% | {m['coverage_percent']:.0f}% |"
        )
    lines += [
        "",
        "## 其他检查",
        "",
        "- 打乱预测表行顺序：结果不变 PASS",
        "- 小写/首尾空格规范化：结果不变 PASS",
        "- 非法选项 Z：记为 INVALID 且不计正确 PASS",
        "- 重复编号：报错 PASS",
        "- 100×80 图像裁剪 (10,20)-(40,50)：输出 30×30 PASS",
        "",
        "结论：评分函数与裁剪逻辑符合预期；以上均为人工构造数据，不代表 MatCha 真实评测结果。",
    ]
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("自测全部通过；写入", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
