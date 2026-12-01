"""训练贝叶斯网络与决策树，运行单个病例，生成 HTML 报告与 Web 演示所需模型。"""
import argparse
import json
from collections import Counter
from html import escape
from pathlib import Path

from bayes import (estimate_network, infer, infer_enumeration,
                   infer_likelihood_weighting)
from data import load_dataset, load_full_dataset
from tree import build_tree, predict, rules, tree_size

ROOT = Path(__file__).resolve().parents[1]
NOTICE = "仅用于教学，不构成医疗建议或临床决策依据。"


def evaluate(rows, labels, classifier):
    """留出集评估：行=真实类，列=预测类。"""
    pairs = Counter((row["label"], classifier(row["x"])) for row in rows)
    matrix = [[pairs[actual, predicted] for predicted in labels] for actual in labels]
    correct = sum(matrix[i][i] for i in range(len(labels)))
    return {"accuracy": correct / len(rows), "matrix": matrix, "size": len(rows)}


def label_value(value):
    return {1: "是", 0: "否", None: "不知道"}.get(value, str(value))


def _matrix_table(matrix, labels):
    headings = "".join(f"<th>{escape(name)}</th>" for name in labels.values())
    rows = "".join(
        f"<tr><th>{escape(labels[key])}</th>"
        + "".join(f"<td>{value}</td>" for value in row) + "</tr>"
        for key, row in zip(labels, matrix)
    )
    return (f"<table><thead><tr><th>真实 / 预测</th>{headings}</tr></thead>"
            f"<tbody>{rows}</tbody></table>")


def render_report(result, features, labels):
    """把已经算好的结果渲染成可离线打开的 HTML。"""
    def fname(key):
        return escape(features.get(key, key))

    def rule_text(rule):
        conditions = " AND ".join(
            fname(key) + " = " + escape(label_value(value))
            for key, value in rule["conditions"]
        )
        return f'IF {conditions or "TRUE"} THEN {escape(labels[rule["label"]])}'

    bars = ""
    for key, probability in result["posterior"]:
        prior = next(p for k, p in result["prior"] if k == key)
        bars += (
            f'<div class="bar-row"><div class="bar-label">{escape(labels[key])}</div>'
            f'<div class="bar-track"><div class="bar-fill" style="width:{probability*100:.4f}%"></div>'
            f'<div class="prior-tick" style="left:{prior*100:.4f}%" title="训练先验 {prior:.2%}"></div></div>'
            f'<div class="bar-num">{probability:.2%}</div></div>'
        )

    path = "".join(
        f'<li>{fname(step["feature"])} = {escape(label_value(step["value"]))}'
        + ("（缺失，回退到当前节点多数类别）" if step["fallback"] else "") + "</li>"
        for step in result["prediction"]["path"]
    )
    prediction = result["prediction"]
    distribution = "、".join(
        f"{escape(labels[key])} {count} 条" for key, count in prediction["counts"].items()
    )
    rule_list = "".join(
        f'<li>{rule_text(rule)}（覆盖 {rule["n"]} 条，置信度 {rule["confidence"]:.2%}）</li>'
        for rule in result["rules"]
    )
    evidence = "、".join(
        f"{fname(key)} = {escape(label_value(value))}"
        for key, value in result["evidence"].items()
    )
    trace = escape(json.dumps(result["elimination"], ensure_ascii=False, indent=2))

    comparison = ""
    if "comparison" in result:
        rows = "".join(
            "<tr><td>" + escape(name) + "</td><td>" + escape(labels[post[0][0]])
            + f"</td><td>{post[0][1]:.4%}</td><td>{z:.5g}</td><td>{detail}</td></tr>"
            for name, (post, z, detail) in result["comparison"].items()
        )
        comparison = (
            "<section><h2>推理策略对照</h2><table><thead><tr>"
            "<th>策略</th><th>Top-1</th><th>概率</th><th>归一化分母 / 样本数</th><th>说明</th>"
            f"</tr></thead><tbody>{rows}</tbody></table></section>"
        )

    evaluations = ""
    if "evaluation" in result:
        evaluations = "<section><h2>留出集评估</h2>"
        for name, metrics in result["evaluation"].items():
            size = metrics.get("size")
            details = (f' · {size["nodes"]} 节点 / {size["leaves"]} 叶 / 深度 {size["depth"]}'
                       if isinstance(size, dict) else "")
            evaluations += (
                f'<h3>{escape(name)} · 准确率 {metrics["accuracy"]:.2%}{details}</h3>'
                + _matrix_table(metrics["matrix"], labels)
            )
        evaluations += "</section>"

    return f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>疾病诊断知识表达实验报告</title><style>
:root{{--ink:#1b2440;--muted:#64748b;--line:#dfe5f0;--bg:#f7f9fc;--accent:#d64550;--blue:#2f6fed}}
*{{box-sizing:border-box}}
body{{font:15px/1.7 system-ui,"Microsoft YaHei",sans-serif;max-width:940px;margin:28px auto;padding:0 20px;color:var(--ink);background:#fff}}
h1{{font-size:28px;margin-bottom:4px}} h2{{font-size:19px;margin:0 0 12px}} h3{{font-size:16px;margin:18px 0 8px}}
.notice{{color:var(--muted);font-size:13px;border-left:3px solid var(--accent);padding-left:10px}}
section{{background:var(--bg);border:1px solid var(--line);border-radius:12px;padding:18px;margin:16px 0;overflow:auto}}
.bar-row{{display:grid;grid-template-columns:130px 1fr 64px;align-items:center;gap:10px;margin:8px 0}}
.bar-track{{position:relative;height:16px;background:#e8edf6;border-radius:8px;overflow:visible}}
.bar-fill{{height:100%;background:linear-gradient(90deg,#2f6fed,#7aa5ff);border-radius:8px;transition:width .4s}}
.prior-tick{{position:absolute;top:-4px;width:2px;height:24px;background:var(--accent)}}
.bar-num{{text-align:right;font-variant-numeric:tabular-nums}}
.legend{{font-size:12px;color:var(--muted)}} pre{{max-height:22rem;overflow:auto;font-size:12px;background:#fff;padding:12px;border-radius:8px}}
summary{{cursor:pointer;font-weight:600}} ul{{margin:8px 0;padding-left:22px}}
table{{border-collapse:collapse;width:100%;font-size:13px}} td,th{{padding:6px 9px;border:1px solid var(--line);text-align:left;background:#fff}}
.badge{{display:inline-block;background:#e8efff;color:var(--blue);border-radius:20px;padding:2px 10px;font-size:13px}}
</style></head><body>
<h1>疾病诊断知识表达实验报告</h1>
<p class="notice">{NOTICE}</p>
<p>病例 <b>{escape(result["case"])}</b> · 数据集 {escape(result["dataset"])} · 测试标签 <b>{escape(labels[result["gold"]])}</b>
<span class="badge">贝叶斯网络 α={result["alpha"]}</span>
<span class="badge">决策树 {escape(result["criterion"])} / 深度{result["max_depth"]} / min_leaf={result["min_leaf"]}</span></p>
<p>输入证据 · {evidence or "无"}</p>
<section><h2>贝叶斯网络后验分布</h2><div class="legend">蓝条 = 后验概率，红线 = 训练先验（未看任何证据）</div>
{bars}<p>归一化分母 Z = {result["normalizer"]:.5g}</p>
<details><summary>展开变量消元顺序和中间因子</summary><pre>{trace}</pre></details></section>
{comparison}
<section><h2>决策树判定路径</h2><ol>{path or "<li>根节点直接给出分类</li>"}</ol>
<p>预测 · <b>{escape(labels[prediction["label"]])}</b> · 叶内置信度 {prediction["confidence"]:.2%}</p>
<p>叶节点类别分布 · {distribution} · 树规模：{result["tree_size"]["nodes"]} 节点 / {result["tree_size"]["leaves"]} 叶 / 深度 {result["tree_size"]["depth"]}</p>
<details><summary>展开全部 IF–THEN 规则与覆盖样本数</summary><ul>{rule_list}</ul></details></section>
{evaluations or "<section><p>运行时加上 --evaluate，即可生成测试集准确率和混淆矩阵。</p></section>"}
</body></html>"""


def build_model_export(train, test, features, labels, network, tree, meta,
                       baseline_tree=None, evaluation=None, featured=None):
    """导出 Web 演示需要的紧凑模型：先验、似然表、树、规则、病例与评估。"""
    cases = []
    indices = [156] + list(range(0, 12))
    seen = set()
    for i in indices:
        if i in seen or i >= len(test):
            continue
        seen.add(i)
        row = test[i]
        cases.append({
            "id": row["id"],
            "evidence": {key: row["x"][key] for key in features},
            "age": row["x"]["age"], "sex": row["x"]["sex"], "label": row["label"],
        })
    if featured is not None:
        cases.insert(0, featured)

    def tree_payload(node):
        return {
            "label": node["label"], "counts": node["counts"], "n": node["n"],
            "feature": node.get("feature"), "gain": node.get("gain"),
            "children": {str(k): tree_payload(v) for k, v in node.get("children", {}).items()},
        }

    models = {"default": {
        "alpha": meta["alpha"], "criterion": meta["criterion"],
        "max_depth": meta["max_depth"], "min_leaf": meta["min_leaf"],
        "prior": [network["Disease"]["cpt"][(key,)] for key in labels],
        "likelihood": {
            feature: {
                "0": [network[feature]["cpt"][(key, 0)] for key in labels],
                "1": [network[feature]["cpt"][(key, 1)] for key in labels],
            } for feature in features
        },
        "tree": tree_payload(tree),
        "treeSize": tree_size(tree),
        "rules": rules(tree),
    }}
    if baseline_tree is not None:
        models["unpruned"] = {
            "alpha": meta["alpha"], "criterion": meta["criterion"],
            "max_depth": None, "min_leaf": 1,
            "prior": models["default"]["prior"],
            "likelihood": models["default"]["likelihood"],
            "tree": tree_payload(baseline_tree),
            "treeSize": tree_size(baseline_tree),
            "rules": rules(baseline_tree),
        }
    return {
        "meta": {
            "notice": NOTICE,
            "dataset": meta["dataset"],
            "trainSize": len(train), "testSize": len(test),
            "generatedBy": "python-lab/run.py --export-model",
        },
        "featureOrder": list(features),
        "features": features,
        "labels": labels,
        "cases": cases,
        "models": models,
        "evaluation": evaluation or {},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=int, default=156, help="测试集本地行号")
    parser.add_argument("--depth", type=int, default=4, help="树的最大深度")
    parser.add_argument("--min-leaf", type=int, default=8, help="最小叶样本数")
    parser.add_argument("--hide", nargs="+", default=[], metavar="FEATURE",
                        help="将指定特征设为未观测，例如 E_123")
    parser.add_argument("--alpha", type=float, default=1.0, help="拉普拉斯平滑系数")
    parser.add_argument("--criterion", choices=["id3", "c45", "gini"], default="id3",
                        help="决策树分裂准则")
    parser.add_argument("--data", choices=["course", "full"], default="course",
                        help="课程子集或完整 raw 抽取的更大子集")
    parser.add_argument("--evaluate", action="store_true", help="运行留出集评估")
    parser.add_argument("--compare", action="store_true", help="对照枚举法与似然加权")
    parser.add_argument("--html", type=Path, help="输出 HTML 报告")
    parser.add_argument("--json", type=Path, help="输出 JSON 结果")
    parser.add_argument("--export-model", type=Path, help="导出 Web 演示模型")
    parser.add_argument("--featured-case", type=int, default=None,
                        help="把测试集某行作为重点病例加入 Web 病例列表")
    args = parser.parse_args()

    dataset_name = "data/ddxplus.js" if args.data == "course" else "data/ddxplus-full.js"
    loaded = (load_dataset(ROOT / "data" / "ddxplus.js") if args.data == "course"
              else load_full_dataset())
    if loaded is None:
        parser.error("未找到 data/ddxplus-full.js，请先运行 tools/build_subset.py")
    train, test, binary_features, labels = loaded
    all_features = dict(binary_features, age="年龄段", sex="性别")
    if not 0 <= args.case < len(test):
        parser.error(f"病例行号须为 0–{len(test) - 1}")
    unknown = set(args.hide) - all_features.keys()
    if unknown:
        parser.error("未知特征：" + "、".join(sorted(unknown)))
    if args.depth < 0 or args.min_leaf < 1 or args.alpha <= 0:
        parser.error("深度 >= 0，最小叶样本数 >= 1，平滑系数 > 0")

    network = estimate_network(train, binary_features, labels, args.alpha)
    tree = build_tree(train, all_features, args.depth, args.min_leaf, args.criterion)
    case = test[args.case]
    evidence = {key: value for key, value in case["x"].items() if key not in args.hide}

    def bayes_prediction(x):
        binary_evidence = {key: x[key] for key in binary_features if key in x}
        return infer(network, "Disease", binary_evidence)

    posterior, normalizer, trace = bayes_prediction(evidence)
    prior = [(key, network["Disease"]["cpt"][(key,)]) for key in labels]
    result = {
        "notice": NOTICE, "case": case["id"], "gold": case["label"],
        "dataset": dataset_name, "alpha": args.alpha, "criterion": args.criterion,
        "max_depth": args.depth, "min_leaf": args.min_leaf,
        "evidence": evidence, "prior": prior,
        "posterior": posterior, "normalizer": normalizer, "elimination": trace,
        "prediction": predict(tree, evidence), "tree_size": tree_size(tree),
        "rules": rules(tree),
    }

    if args.compare:
        binary_evidence = {key: evidence[key] for key in binary_features if key in evidence}
        enum_post, enum_z, hidden_count = infer_enumeration(
            network, "Disease", binary_evidence)
        lw_post, lw_z, samples = infer_likelihood_weighting(
            network, "Disease", binary_evidence, samples=20000, seed=7)
        result["comparison"] = {
            "变量消元（精确）": (posterior, normalizer, f"{len(trace)} 次消元 / 峰值 {max((t['product_rows'] for t in trace), default=1)} 行"),
            "枚举法（精确）": (enum_post, enum_z, f"枚举 {hidden_count} 个隐藏变量"),
            "似然加权（近似）": (lw_post, lw_z, f"{samples} 个样本，seed=7"),
        }

    baseline = None
    if args.evaluate or args.export_model:
        baseline = build_tree(train, all_features, max_depth=None, min_leaf=1,
                              criterion=args.criterion)
    if args.evaluate:
        result["evaluation"] = {
            "贝叶斯网络": evaluate(test, labels, lambda x: bayes_prediction(x)[0][0][0]),
            "预剪枝决策树": dict(evaluate(test, labels, lambda x: predict(tree, x)["label"]),
                               size=tree_size(tree)),
            "未设预剪枝限制": dict(evaluate(test, labels, lambda x: predict(baseline, x)["label"]),
                               size=tree_size(baseline)),
        }

    if args.html:
        args.html.parent.mkdir(parents=True, exist_ok=True)
        args.html.write_text(render_report(result, all_features, labels), encoding="utf-8")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    featured = None
    if args.featured_case is not None:
        if not 0 <= args.featured_case < len(test):
            parser.error(f"重点病例行号须为 0–{len(test) - 1}")
        row = test[args.featured_case]
        featured = {
            "id": f"featured-{args.featured_case}",
            "sourceId": row["id"],
            "evidence": {key: row["x"][key] for key in binary_features},
            "age": row["x"]["age"], "sex": row["x"]["sex"], "label": row["label"],
        }
    if args.export_model:
        export = build_model_export(
            train, test, binary_features, labels, network, tree,
            {"alpha": args.alpha, "criterion": args.criterion,
             "max_depth": args.depth, "min_leaf": args.min_leaf, "dataset": dataset_name},
            baseline_tree=baseline, evaluation=result.get("evaluation"), featured=featured,
        )
        args.export_model.parent.mkdir(parents=True, exist_ok=True)
        args.export_model.write_text(json.dumps(export, ensure_ascii=False), encoding="utf-8")
        print(f"已导出模型：{args.export_model}")
    print(json.dumps({
        "case": result["case"], "gold": labels[result["gold"]],
        "top1": labels[posterior[0][0]], "posterior": posterior,
        "tree_prediction": labels[result["prediction"]["label"]],
        "evaluation": {k: round(v["accuracy"], 4)
                       for k, v in result.get("evaluation", {}).items()},
        "trace_steps": len(trace),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
