"""为完整数据子集中的重点病例生成逐步知识推导页面。

用法：
    python tools/case_study.py --index 279 --out reports/case-study-279.html
"""
import argparse
import html
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python-lab"))
from bayes import estimate_network, infer  # noqa: E402
from data import load_full_dataset  # noqa: E402
from tree import build_tree, predict, tree_size  # noqa: E402

CSS = """
:root{--ink:#18233d;--muted:#64748b;--line:#dfe5f0;--bg:#f5f7fb;--blue:#2f6fed;--amber:#d97706;--green:#0f9d6e}
*{box-sizing:border-box}body{font:14px/1.7 system-ui,"Microsoft YaHei",sans-serif;color:var(--ink);background:var(--bg);margin:0;padding:24px 14px}
main{max-width:1080px;margin:auto;background:#fff;border:1px solid var(--line);border-radius:14px;padding:28px 34px}
h1{font-size:26px;margin:0 0 4px}h2{font-size:18px;margin:28px 0 10px;border-bottom:1px solid var(--line);padding-bottom:7px}
h3{font-size:15px;margin:18px 0 6px}p{margin:8px 0}.lead{color:var(--muted)}
table{border-collapse:collapse;width:100%;font-size:12.5px;margin:10px 0}th,td{border:1px solid var(--line);padding:5px 7px;text-align:center}
th:first-child,td:first-child{text-align:left}th{background:#eef2f9}
tr.positive td{background:#e8efff}tr.winner td{background:#e6f7f0;font-weight:700}
.tag{display:inline-block;border-radius:20px;padding:2px 10px;font-size:12px;background:#e8efff;color:var(--blue);margin-right:6px}
.tag.green{background:#e6f7f0;color:var(--green)}.tag.amber{background:#fff3e0;color:var(--amber)}
.box{background:var(--bg);border-left:3px solid var(--blue);border-radius:6px;padding:10px 14px;margin:12px 0}
.box.warn{border-left-color:var(--amber)}
code{background:#eef2f9;padding:1px 4px;border-radius:4px}
.bar{height:9px;background:#edf1f8;border-radius:5px;overflow:hidden;display:inline-block;width:90px;vertical-align:middle;margin-right:6px}
.bar i{display:block;height:100%;background:var(--blue)}
"""


def table(head, rows, marks=None):
    marks = marks or {}
    out = "<table><thead><tr>" + "".join(f"<th>{html.escape(str(h))}</th>" for h in head) + "</tr></thead><tbody>"
    for i, row in enumerate(rows):
        cls = marks.get(i, "")
        out += f'<tr class="{cls}">' + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>"
    return out + "</tbody></table>"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=int, default=279, help="测试集本地行号")
    parser.add_argument("--out", type=Path, default=Path("reports/case-study-279.html"))
    args = parser.parse_args()

    train, test, features, labels = load_full_dataset()
    if not 0 <= args.index < len(test):
        parser.error(f"行号范围 0–{len(test) - 1}")
    case = test[args.index]
    network = estimate_network(train, features, labels)
    all_features = dict(features, age="年龄段", sex="性别")
    tree = build_tree(train, all_features, 4, 8)
    evidence = {k: case["x"][k] for k in features}
    posterior, z, trace = infer(network, "Disease", evidence)
    prediction = predict(tree, case["x"])

    label_names = [labels[k] for k in labels]
    prior = [network["Disease"]["cpt"][(k,)] for k in labels]

    # 证据表 + 条件概率表
    ev_rows = []
    likelihood_rows = []
    marks = {}
    for idx, f in enumerate(features):
        v = evidence[f]
        ev_rows.append([features[f], "是" if v else "否"])
        cells = [f"{network[f]['cpt'][(k, v)]:.4f}" for k in labels]
        likelihood_rows.append([features[f]] + cells)
        if v == 1:
            marks[idx] = "positive"

    # 逐步推理：按信息贡献从大到小加入证据，展示后验变化
    def run_with(subset):
        post, zz, _ = infer(network, "Disease", subset)
        return {k: p for k, p in post}, zz

    contrib = []
    for f in features:
        v = evidence[f]
        p_top = network[f]["cpt"][(posterior[0][0], v)]
        p_mix = sum(prior[i] * network[f]["cpt"][(k, v)] for i, k in enumerate(labels))
        contrib.append((f, math.log(max(p_top, 1e-12)) - math.log(max(p_mix, 1e-12))))
    order = [f for f, _ in sorted(contrib, key=lambda item: -item[1])]

    steps = []
    subset = {}
    current, _ = run_with(subset)
    steps.append(("先验（无证据）", "—", current))
    for i, f in enumerate(order, 1):
        subset[f] = evidence[f]
        current, _ = run_with(subset)
        steps.append((f"{i}. 加入 {features[f]}", "是" if evidence[f] else "否", current))
    final, final_z = run_with(evidence)

    step_rows = []
    for i, (title, value, dist) in enumerate(steps):
        cells = [f"{dist[k]:.1%}" for k in labels]
        step_rows.append([title + (f"（{value}）" if value != "—" else ""),
                          f"已加入 {max(0, i - 1)} 项"] + cells)

    # 未归一化权重
    weights = {k: prior[i] for i, k in enumerate(labels)}
    for f in features:
        v = evidence[f]
        for k in labels:
            weights[k] *= network[f]["cpt"][(k, v)]
    weight_rows = []
    for i, k in enumerate(labels):
        p = next(p for key, p in posterior if key == k)
        cls = "winner" if k == posterior[0][0] else ""
        weight_rows.append([labels[k], f"{prior[i]:.4f}", f"{weights[k]:.6g}",
                            f"{p:.4%}", f'<span class="bar"><i style="width:{p*100:.1f}%"></i></span>'])

    contrib_rows = []
    for f, value in sorted(contrib, key=lambda item: -item[1]):
        contrib_rows.append([features[f], "是" if evidence[f] else "否",
                             f"{value:+.3f}", f"{math.exp(value):.2f}×"])

    tree_rows = []
    for i, s in enumerate(prediction["path"], 1):
        tree_rows.append([i, features.get(s["feature"], s["feature"]),
                          "是" if s["value"] == 1 else "否" if s["value"] == 0 else str(s["value"]),
                          "回退" if s["fallback"] else "进入子节点"])
    leaf_rows = [[labels[k], str(v)] for k, v in prediction["counts"].items()]

    evidence_text = "、".join(features[f] + "=是" for f in features if evidence[f] == 1)
    gold_name = labels[case["label"]]
    bn_name = labels[posterior[0][0]]
    dt_name = labels[prediction["label"]]
    size = tree_size(tree)

    body = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>重点病例知识推导 · {case['id']}</title>
<style>{CSS}</style></head><body><main>
<h1>重点病例知识推导 · {case['id']}</h1>
<p class="lead">数据来源：群文件完整 DDXPlus 的官方 test.csv（经 <code>tools/build_subset.py</code> 抽取，10000 / 2500 子集）。
本病例与教程的 test-156 完全不同。</p>
<p><span class="tag green">金标准 {html.escape(gold_name)}</span>
<span class="tag">贝叶斯 Top-1 {html.escape(bn_name)} · {posterior[0][1]:.2%}</span>
<span class="tag amber">决策树 {html.escape(dt_name)} · 叶内置信度 {prediction['confidence']:.1%}</span></p>
<p>{html.escape(case['x']['age'])} · {case['x']['sex']} · 阳性证据：{html.escape(evidence_text)}；其余 13 项均为已观测的“否”。</p>

<h2>1. 已知：先验与条件概率表</h2>
<p>该子集按疾病等量抽样，所以五种疾病的先验都是 0.2。贝叶斯网络只从训练集估计 <code>P(证据 | 疾病)</code>，下表为本案 16 项证据对应的条件概率（列按疾病顺序）。</p>
{table(["疾病"] + label_names, [[labels[k]] + [f"{prior[i]:.4f}" for i, k in enumerate(labels)] for i, k in enumerate(labels)])}
<h3>16 项证据的条件概率 P(证据取值 | 疾病)</h3>
{table(["证据"] + label_names, likelihood_rows, marks)}
<p class="lead">高亮行 = 本案中为“是”的证据。注意：很多“否”的证据本身也携带很强的区分信息，例如 COPD 史 = 否 会大幅降低支气管炎/肺炎的概率。</p>

<h2>2. 逐步推理：证据如何改变后验</h2>
<p>按每项证据的信息贡献从大到小依次加入，观察后验分布的变化。表中显示每个疾病在当前证据下的后验概率。</p>
{table(["推理步骤", "已加入证据数"] + label_names, step_rows)}
<div class="box">关键点：先验是均匀的 (0.2, 0.2, 0.2, 0.2, 0.2)；每加入一项证据，就按 <code>P(e|d)</code> 给各疾病乘一个权重，最后归一化。
“否”的证据同样参与乘法，因此本案 13 项阴性证据把支气管炎和肺炎几乎压到 0。</div>

<h2>3. 最终结果：未归一化权重与后验</h2>
{table(["疾病", "先验 P(d)", "∏ P(e|d) 后的权重", "后验 P(d|e)", "概率条"], weight_rows, {0: "winner"})}
<p>归一化分母 Z = {final_z:.6g}；变量消元记录共 {len(trace)} 步（本案 16 项证据全部观测，隐藏变量数为 0）。</p>

<h2>4. 哪项证据最关键的？</h2>
<p>贡献定义为 <code>log P(e|Top-1) − log Σ_d P(d)·P(e|d)</code>，正值表示这项证据支持 Top-1 疾病。</p>
{table(["证据", "取值", "贡献 (log)", "似然比"], contrib_rows)}

<h2>5. 决策树为什么判成别的病？</h2>
<p>树规模：{size['nodes']} 节点 / {size['leaves']} 叶 / 深度 {size['depth']}。本案走的是一条完全“正常”的路径，没有任何缺失回退：</p>
{table(["步骤", "检查特征", "取值", "动作"], tree_rows)}
<p>到达叶子时，该节点覆盖 {prediction['n']} 条训练样本，类别分布为：</p>
{table(["疾病", "样本数"], leaf_rows)}
<div class="box warn">决策树只看这条路径上的 4 个特征（COPD 史、乏力、咽痛、咳痰），其余 12 项证据在到达叶子后都被丢弃。该叶子中过敏性鼻窦炎样本占 {(prediction['counts'].get('sinu',0)/prediction['n']):.1%}，于是树给出高置信度的错误结论。贝叶斯网络则把全部 16 项证据都乘进似然，最终更接近金标准。</div>

<h2>6. 结论</h2>
<p>本例说明：在证据多而分散的情况下，决策树的路径解释性很强，但一条路径只用到少数特征；朴素贝叶斯网络虽然假设条件独立，却能利用所有证据做加权累积。
两者不一致时，比单一模型的准确率数字更值得分析。教学用途，不构成医疗建议。</p>
</main></body></html>"""

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(body, encoding="utf-8")
    print("已生成:", args.out)
    print("病例:", case["id"], "金标准:", gold_name, "BN:", bn_name, f"{posterior[0][1]:.2%}",
          "DT:", dt_name, f"{prediction['confidence']:.1%}")


if __name__ == "__main__":
    main()
