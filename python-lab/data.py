"""读取 DDXPlus 教学子集，拆开特征 x 和标签 label。

支持两份数据：
  data/ddxplus.js      课程网站提供的 4000/1000 教学子集
  data/ddxplus-full.js 从群文件完整 raw CSV 抽取的更大子集（可选）

路径以当前文件为基准，因此从任何目录启动命令都能找到数据。
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"


def age_group(age):
    """ID3 按离散取值开分支，把连续年龄放进 4 个区间。"""
    if age < 18:
        return "未成年"
    if age < 40:
        return "18–39"
    if age < 65:
        return "40–64"
    return "65+"


def load_dataset(path=None):
    """返回 (train, test, features, labels)。

    features: {特征代码: 中文名}
    labels:   {疾病代码: 中文名}
    每行记录: {"id": ..., "x": {特征: 取值}, "label": 疾病代码}
    """
    if path is None:
        path = DATA_DIR / "ddxplus.js"
    source = Path(path).read_text(encoding="utf-8")
    _, found, payload = source.partition("window.DDXPLUS =")
    if not found:
        raise ValueError("未找到数据的 JSON 内容")
    raw = json.loads(payload.strip().removesuffix(";"))

    features = {item["k"]: item["n"] for item in raw["features"]}
    labels = {item["k"]: item["n"] for item in raw["diseases"]}
    label_keys = list(labels)

    def decode_rows(split):
        rows = []
        for index, (age, sex, label_index, mask) in enumerate(raw[split]):
            # 第 bit 位为 1 表示该证据存在，0 表示已观测到不存在。
            x = {key: (mask >> bit) & 1 for bit, key in enumerate(features)}
            x.update(age=age_group(age), sex="男" if sex else "女")
            rows.append({
                "id": f"{split}-{index}",
                "x": x,
                "label": label_keys[label_index],
            })
        return rows

    return decode_rows("train"), decode_rows("test"), features, labels


def load_full_dataset():
    """读取从完整 raw CSV 抽取的大子集，不存在时返回 None。"""
    path = DATA_DIR / "ddxplus-full.js"
    return load_dataset(path) if path.exists() else None
