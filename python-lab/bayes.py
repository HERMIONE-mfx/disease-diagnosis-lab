"""朴素贝叶斯网络：参数估计、变量消元精确推理，以及两种对照推理策略。

网络结构固定为 Disease -> 16 个二值证据（给定疾病后条件独立）。
未知证据在变量消元中被求和掉；枚举法是它的慢速对照，似然加权是近似对照。
"""
from collections import Counter, defaultdict
from functools import reduce
from itertools import product
import random


def estimate_network(rows, features, labels, alpha=1.0):
    """只用训练集估计 CPT，拉普拉斯平滑避免零概率。"""
    if not rows or not alpha > 0:
        raise ValueError("需要非空训练集和正的平滑系数")
    totals = Counter(row["label"] for row in rows)
    positive = Counter(
        (row["label"], feature) for row in rows
        for feature in features if row["x"][feature] == 1
    )
    prior = {
        (label,): (totals[label] + alpha) / (len(rows) + alpha * len(labels))
        for label in labels
    }
    network = {"Disease": {"parents": (), "domain": tuple(labels), "cpt": prior}}
    for feature in features:
        cpt = {}
        for label in labels:
            p = (positive[label, feature] + alpha) / (totals[label] + 2 * alpha)
            cpt[label, 0] = 1 - p
            cpt[label, 1] = p
        network[feature] = {"parents": ("Disease",), "domain": (0, 1), "cpt": cpt}
    return network


def restrict(scope, table, evidence):
    """固定证据列，保留与证据一致的行。"""
    fixed = [(i, evidence[key]) for i, key in enumerate(scope) if key in evidence]
    remaining = [i for i, key in enumerate(scope) if key not in evidence]
    return tuple(scope[i] for i in remaining), {
        tuple(values[i] for i in remaining): p
        for values, p in table.items()
        if all(values[i] == value for i, value in fixed)
    }


def multiply(left, right):
    """连接共享变量取值相同的行，再把权重相乘。"""
    scope_a, table_a = left
    scope_b, table_b = right
    common = [(i, scope_b.index(key)) for i, key in enumerate(scope_a) if key in scope_b]
    extra = [i for i, key in enumerate(scope_b) if key not in scope_a]
    scope = scope_a + tuple(scope_b[i] for i in extra)
    table = {}
    for a, pa in table_a.items():
        for b, pb in table_b.items():
            if all(a[i] == b[j] for i, j in common):
                table[a + tuple(b[i] for i in extra)] = pa * pb
    return scope, table


def sum_out(factor, variable):
    """对变量求和，即边缘化。"""
    scope, table = factor
    index = scope.index(variable)
    result = defaultdict(float)
    for values, p in table.items():
        result[values[:index] + values[index + 1:]] += p
    return scope[:index] + scope[index + 1:], dict(result)


def infer(network, query, evidence, order=None):
    """变量消元精确推理。返回 (排序后验, 归一化分母 Z, 消元记录)。

    evidence 是已观测变量字典；未给出的变量自动对两种取值求和，
    因此“没有咳嗽”和“没问过咳嗽”得到不同结果。
    """
    if query not in network or query in evidence:
        raise ValueError("查询变量必须存在且未被观测")
    for key, value in evidence.items():
        if key not in network or value not in network[key]["domain"]:
            raise ValueError(f"非法证据：{key}={value}")
    hidden = [key for key in network if key != query and key not in evidence]
    order = hidden if order is None else list(order)
    if len(order) != len(hidden) or set(order) != set(hidden):
        raise ValueError("消元顺序须恰好包含全部隐藏变量")

    factors = [
        restrict(node["parents"] + (key,), node["cpt"], evidence)
        for key, node in network.items()
    ]
    trace = []
    for variable in order:
        bucket = [factor for factor in factors if variable in factor[0]]
        product = reduce(multiply, bucket)
        scope, table = sum_out(product, variable)
        trace.append({
            "variable": variable,
            "input_scopes": [factor[0] for factor in bucket],
            "product_rows": len(product[1]),
            "result_scope": scope,
            "result": [{"values": values, "weight": p} for values, p in table.items()],
        })
        factors = [factor for factor in factors if variable not in factor[0]]
        factors.append((scope, table))

    _, final = reduce(multiply, factors)
    normalizer = sum(final.values())
    if normalizer <= 0:
        raise ValueError("证据联合概率为零，后验无定义")
    posterior = [(value, final.get((value,), 0) / normalizer)
                 for value in network[query]["domain"]]
    return sorted(posterior, key=lambda item: -item[1]), normalizer, trace


def infer_enumeration(network, query, evidence):
    """枚举法精确推理：枚举全部隐藏变量赋值后累加联合概率。"""
    hidden = [key for key in network if key != query and key not in evidence]
    domain = network[query]["domain"]
    weights = {value: 0.0 for value in domain}
    for assignment in product(*(network[key]["domain"] for key in hidden)):
        full = dict(evidence)
        full.update(zip(hidden, assignment))
        for value in domain:
            full[query] = value
            joint = 1.0
            for key, node in network.items():
                args = tuple(full[parent] for parent in node["parents"]) + (full[key],)
                joint *= node["cpt"][args]
            weights[value] += joint
    normalizer = sum(weights.values())
    posterior = sorted(((value, weight / normalizer) for value, weight in weights.items()),
                       key=lambda item: -item[1])
    return posterior, normalizer, len(hidden)


def infer_likelihood_weighting(network, query, evidence, samples=20000, seed=0):
    """似然加权近似推理：固定证据，按其父节点状态下的条件概率加权。"""
    rnd = random.Random(seed)
    query_domain = network[query]["domain"]
    weights = {value: 0.0 for value in query_domain}
    evidence_keys = list(evidence)
    for _ in range(samples):
        draw = rnd.random()
        disease = None
        for value in query_domain:
            draw -= network[query]["cpt"][(value,)]
            if draw <= 0:
                disease = value
                break
        if disease is None:
            disease = query_domain[-1]
        weight = 1.0
        for key in evidence_keys:
            weight *= network[key]["cpt"][(disease, evidence[key])]
        weights[disease] += weight
    normalizer = sum(weights.values())
    if normalizer <= 0:
        raise ValueError("所有样本权重为零")
    posterior = sorted(((value, weight / normalizer) for value, weight in weights.items()),
                       key=lambda item: -item[1])
    return posterior, normalizer, samples
