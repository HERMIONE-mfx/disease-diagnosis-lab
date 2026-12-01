"""从 DDXPlus 官方完整 train.csv / test.csv 抽取呼吸道子集，导出浏览器可用的 JS。

用法：
    python tools/build_subset.py --train /path/to/train.csv --test /path/to/test.csv \
        --per-train 2000 --per-test 500 --out data/ddxplus-full.js

输出格式与课程 data/ddxplus.js 完全一致，因此 python-lab 可直接读取。
"""
import argparse
import ast
import csv
import io
import json
import os
import random
from pathlib import Path

DISEASES = [
    ("URTI", "上呼吸道感染", "urti"),
    ("Bronchitis", "支气管炎", "bron"),
    ("Pneumonia", "肺炎", "pneu"),
    ("Influenza", "流感", "flu"),
    ("Allergic sinusitis", "过敏性鼻窦炎", "sinu"),
]
FEATURES = [
    ("E_181", "鼻塞/流涕", "symptom"),
    ("E_97", "咽痛", "symptom"),
    ("E_201", "咳嗽", "symptom"),
    ("E_77", "咳痰", "symptom"),
    ("E_66", "呼吸困难", "symptom"),
    ("E_94", "寒战", "symptom"),
    ("E_50", "多汗", "symptom"),
    ("E_144", "肌肉酸痛", "symptom"),
    ("E_161", "食欲下降", "symptom"),
    ("E_88", "乏力", "symptom"),
    ("E_219", "夜间加重", "symptom"),
    ("E_214", "喘鸣", "symptom"),
    ("E_79", "吸烟", "risk"),
    ("E_123", "COPD 史", "risk"),
    ("E_222", "二手烟", "risk"),
    ("E_41", "接触史", "risk"),
]


def take(path, per, seed):
    """每种病随机抽 per 条，返回 [(age, sex, disease_index, mask)]。"""
    rnd = random.Random(seed)
    buckets = {k: [] for k, _, _ in DISEASES}
    index = {k: i for i, (k, _, _) in enumerate(DISEASES)}
    codes = [c for c, _, _ in FEATURES]
    with io.open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            pathology = row["PATHOLOGY"]
            if pathology not in buckets or len(buckets[pathology]) >= per * 2:
                continue
            try:
                evidences = set(ast.literal_eval(row["EVIDENCES"]))
            except Exception:
                continue
            mask = 0
            for bit, code in enumerate(codes):
                if code in evidences:
                    mask |= 1 << bit
            try:
                age = int(round(float(row["AGE"])))
            except Exception:
                age = 40
            age = max(0, min(110, age))
            buckets[pathology].append([age, 1 if row["SEX"] == "M" else 0,
                                       index[pathology], mask])
    out = []
    for bucket in buckets.values():
        rnd.shuffle(bucket)
        out.extend(bucket[:per])
    rnd.shuffle(out)
    return out, {k: len(v) for k, v in buckets.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("data/ddxplus-full.js"))
    parser.add_argument("--per-train", type=int, default=2000)
    parser.add_argument("--per-test", type=int, default=500)
    parser.add_argument("--seed", type=int, default=20260901)
    args = parser.parse_args()

    train_rows, train_pool = take(args.train, args.per_train, args.seed)
    test_rows, test_pool = take(args.test, args.per_test, args.seed)
    data = {
        "meta": {
            "name": "DDXPlus",
            "cite": "Tchango et al. DDXPlus: A new dataset for automated medical diagnosis. "
                    "NeurIPS 2022 Datasets & Benchmarks Track.",
            "license": "按 DDXPlus 原发布协议（CC BY 4.0）",
            "split": "训练集取自官方 train.csv，测试集取自官方 test.csv（互不重叠）",
            "trainRows": len(train_rows), "testRows": len(test_rows),
            "perDisease": args.per_train,
            "note": "从群文件完整 raw CSV 抽取的呼吸道子集；16 个二元证据 + 年龄 + 性别",
        },
        "features": [{"k": c, "n": n, "type": t} for c, n, t in FEATURES],
        "diseases": [{"en": e, "n": n, "k": k} for e, n, k in DISEASES],
        "train": train_rows,
        "test": test_rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with io.open(args.out, "w", encoding="utf-8") as f:
        f.write("/* DDXPlus 呼吸道子集 —— 由官方完整 CSV 抽样生成，勿手工编辑 */\n")
        f.write("window.DDXPLUS = ")
        json.dump(data, f, ensure_ascii=False, separators=(",", ":"))
        f.write(";\n")
    print(f"训练 {len(train_rows)} 条 / 测试 {len(test_rows)} 条 -> {args.out}")
    print(f"候选池：train={train_pool}, test={test_pool}")


if __name__ == "__main__":
    main()
