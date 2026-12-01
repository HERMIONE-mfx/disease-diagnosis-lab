"""ID3 / C4.5 决策树：建树、预剪枝、预测回退、规则提取、规模统计。"""
from collections import Counter, defaultdict
from math import log2


def entropy(rows):
    counts = Counter(row["label"] for row in rows)
    return -sum((count / len(rows)) * log2(count / len(rows))
                for count in counts.values())


def gini(rows):
    counts = Counter(row["label"] for row in rows)
    return 1 - sum((count / len(rows)) ** 2 for count in counts.values())


def score_split(rows, feature, criterion="id3"):
    """返回 (分裂得分, 分组)。id3=信息增益，c45=信息增益率，gini=基尼下降。"""
    if criterion not in ("id3", "c45", "gini"):
        raise ValueError("criterion 只能是 id3 / c45 / gini")
    groups = defaultdict(list)
    for row in rows:
        groups[row["x"][feature]].append(row)
    n = len(rows)
    if criterion == "gini":
        score = gini(rows) - sum(len(group) / n * gini(group) for group in groups.values())
    else:
        remaining = sum(len(group) / n * entropy(group) for group in groups.values())
        score = entropy(rows) - remaining
        if criterion == "c45":
            split_info = -sum((len(group) / n) * log2(len(group) / n)
                              for group in groups.values())
            score = score / split_info if split_info > 0 else 0.0
    return score, dict(groups)


def build_tree(rows, features, max_depth=4, min_leaf=8, criterion="id3"):
    """递归建树。根深度为 0，min_leaf 是每个分支的最小样本门槛。"""
    if not rows or min_leaf < 1 or (max_depth is not None and max_depth < 0):
        raise ValueError("检查训练集、深度和最小叶样本数")

    def grow(subset, available, depth):
        counts = Counter(row["label"] for row in subset)
        label = min(counts, key=lambda key: (-counts[key], key))
        node = {"label": label, "counts": dict(counts), "n": len(subset)}
        if len(counts) == 1 or (max_depth is not None and depth >= max_depth):
            return node
        best_score = 1e-9
        best = None
        for feature in available:
            score, groups = score_split(subset, feature, criterion)
            if len(groups) > 1 and min(map(len, groups.values())) >= min_leaf and score > best_score:
                best_score = score
                best = feature, groups
        if best is None:
            return node
        feature, groups = best
        remaining = [key for key in available if key != feature]
        node.update(
            feature=feature, gain=best_score, criterion=criterion,
            children={value: grow(group, remaining, depth + 1)
                      for value, group in groups.items()},
        )
        return node

    return grow(rows, list(features), 0)


def predict(node, evidence):
    """沿证据走树；缺失或未见取值时回退到当前节点多数类。"""
    path = []
    while "children" in node:
        feature = node["feature"]
        value = evidence.get(feature)
        child = node["children"].get(value)
        path.append({"feature": feature, "value": value, "fallback": child is None})
        if child is None:
            break
        node = child
    return {
        "label": node["label"], "path": path, "counts": node["counts"],
        "n": node["n"], "confidence": node["counts"][node["label"]] / node["n"],
        "fallback": bool(path and path[-1]["fallback"]),
    }


def rules(node, conditions=()):
    """遍历叶子，输出 IF–THEN 规则及覆盖样本数、置信度。"""
    if "children" not in node:
        return [{
            "conditions": conditions, "label": node["label"], "n": node["n"],
            "confidence": node["counts"][node["label"]] / node["n"],
        }]
    return [
        rule for value, child in node["children"].items()
        for rule in rules(child, conditions + ((node["feature"], value),))
    ]


def tree_size(node):
    if "children" not in node:
        return {"nodes": 1, "leaves": 1, "depth": 0}
    children = [tree_size(child) for child in node["children"].values()]
    return {
        "nodes": 1 + sum(child["nodes"] for child in children),
        "leaves": sum(child["leaves"] for child in children),
        "depth": 1 + max(child["depth"] for child in children),
    }
