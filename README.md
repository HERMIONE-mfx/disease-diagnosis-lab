# 疾病诊断 · 知识表达实验（DDXPlus 呼吸道子集）

从零实现的疾病诊断系统：一个朴素贝叶斯网络（变量消元精确推理）和一个 ID3 决策树（信息增益 + 预剪枝）。两者使用同一份 DDXPlus 教学数据，可对照同一病例的「概率更新」与「规则路径」。

> 仅用于教学，不构成医疗建议或临床决策依据。

## 目录结构

```
disease-diagnosis-lab/
├── data/
│   ├── ddxplus.js          # 课程网站提供的 4000 / 1000 教学子集
│   └── ddxplus-full.js     # 由群文件完整 raw CSV 抽取的 10000 / 2500 子集
├── python-lab/
│   ├── data.py             # 读取 JSON，位掩码解码，年龄分箱
│   ├── bayes.py            # CPT 估计 + 变量消元 + 枚举/似然加权对照
│   ├── tree.py             # 熵、信息增益、ID3/C4.5/基尼、预测回退、规则提取
│   └── run.py              # 命令行入口：报告、评估、Web 模型导出
├── tools/
│   ├── build_subset.py     # 从官方完整 CSV 重新抽取子集
│   ├── case_study.py       # 为重点病例生成逐步知识推导页面
│   └── md_to_html.py       # 把实验报告转成内嵌图片的单文件 HTML
├── docs/
│   ├── index.html          # 升级版交互演示（无外部依赖）
│   ├── style.css
│   ├── app.js
│   ├── model.json          # Python 导出的课程子集模型
│   └── model-full.json     # Python 导出的完整抽取模型
├── reports/                # 自动生成的 HTML 报告与 JSON 结果
├── screenshots/            # 运行截图
└── 实验报告.md / 实验报告.html
```

## 环境

Python 3.9 或更新版本，仅需标准库（无第三方依赖）。浏览器演示需要任意静态 HTTP 服务。

## 快速开始

在项目根目录执行：

```bash
# 1. 单个病例：贝叶斯后验 + 决策树路径 + 留出集评估 + 离线 HTML 报告
python python-lab/run.py --case 156 --evaluate --html reports/report.html

# 2. 模拟缺失证据（把 COPD 史 E_123 设为未观测）
python python-lab/run.py --case 156 --hide E_123 --html reports/missing.html

# 3. 推理策略对照：变量消元 / 枚举法 / 似然加权
python python-lab/run.py --case 156 --hide E_123 E_181 E_97 E_77 --compare --html reports/strategy.html

# 4. 在完整 raw 抽取的更大子集上评估
python python-lab/run.py --data full --case 156 --evaluate --html reports/evaluation-full.html

# 5. 重新导出 Web 演示需要的模型（完整数据集版把 test-279 作为重点病例置顶）
python python-lab/run.py --evaluate --export-model docs/model.json --html reports/report.html
python python-lab/run.py --data full --featured-case 279 --evaluate --export-model docs/model-full.json

# 6. 为重点病例生成逐步知识推导页面
python tools/case_study.py --index 279 --out reports/case-study-279.html
```

打开交互演示（需要用 HTTP 服务，浏览器不允许 `file://` 下的 fetch）：

```bash
python -m http.server 8000 --directory docs
# 浏览器打开 http://localhost:8000/
```

演示支持：病例切换、16 个症状三态切换（是 / 否 / 不知道）、年龄性别、后验概率条与训练先验对照、证据贡献排序、决策树路径与缺失回退、预剪枝/无剪枝树切换、课程子集/完整抽取数据集切换、留出集混淆矩阵、导出实验 JSON。

## 核心机制

- **贝叶斯网络**：结构固定为 `Disease → 16 个二值证据`，给定疾病后条件独立。CPT 用拉普拉斯平滑估计：`P(是|d) = (阳性数 + α) / (该类数 + 2α)`。
- **变量消元**：`restrict → multiply → sum_out`，未观测变量被求和掉，所以「没有咳嗽（0）」与「没问过咳嗽（省略）」结果不同。返回归一化分母 Z 与逐步中间因子，便于报告展示。
- **决策树**：ID3 信息增益递归建树，预剪枝要求每个分支至少 `min_leaf` 个样本；预测遇到缺失或未见取值时回退到当前节点多数类；遍历叶子得到 IF–THEN 规则及覆盖率。
- **对照实验**：枚举法与变量消元给出完全相同的精确后验；似然加权在固定证据下按证据似然加权采样，结果接近但有随机误差。
- **升级点**：相对教程代码，增加了 C4.5 增益率与基尼下降选项、三种推理策略对照、完整 raw 数据抽取脚本、双数据集 Web 演示、证据贡献解释、混淆矩阵可视化，以及来自完整数据集的重点病例 `test-279` 逐步推导页面（`reports/case-study-279.html`）。该病例中贝叶斯网络判对（上呼吸道感染 59.83%），决策树因路径只用 4 个特征而误判为过敏性鼻窦炎（叶内置信度 77.8%）。

## 结果（课程子集 4000 / 1000）

| 模型 | 测试集准确率 |
| --- | ---: |
| 贝叶斯网络 | 97.8% |
| 预剪枝决策树（深度 4，min_leaf 8） | 85.8% |
| 未设预剪枝限制的决策树 | 96.5% |

完整 raw 抽取子集（10000 / 2500）上分别为 98.28%、85.60%、97.64%。

## 数据来源

- 原版：[DDXPlus](https://github.com/mila-iqia/ddxplus)（Tchango et al., NeurIPS 2022 Datasets & Benchmarks Track，CC BY 4.0）
- 课程子集：实验网站 `data/ddxplus.js`
- 完整子集：由群文件 `ddxplus-raw.zip` 的 `train.csv` / `test.csv` 通过 `tools/build_subset.py` 按固定种子抽取，与课程子集格式一致
- 由于类别经过等量抽样，类别先验不能解释为真实发病率。

## 在线演示

https://hermione-mfx.github.io/disease-diagnosis-lab/

## GitHub

https://github.com/HERMIONE-mfx/disease-diagnosis-lab
