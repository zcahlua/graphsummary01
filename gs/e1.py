"""E1：四个离散输入、三块、事后观测 W 下的精确最小最坏相对误差。"""

import json
from fractions import Fraction
from itertools import combinations, product
from math import comb
from typing import NamedTuple

from .exact import resume_units, table3
from .graphs import EDGES
from .io_utils import write_csv


INPUTS = tuple(product(range(4), repeat=3))
PAIRS = tuple(combinations(range(len(INPUTS)), 2))
ROLES = {"shared": (0, 0, 0), "center_leaf": (0, 1, 1), "independent": (0, 1, 2)}


class Witness(NamedTuple):
    ratio: Fraction
    counts: tuple
    low: tuple
    high: tuple


def alphabet(d, amplitude):
    """幅度用整数百分数。输入 ID 0,1,2,3 依次对应 --、-+、+-、++。"""
    if type(d) is not int or d < 3 or type(amplitude) is not int or not 1 <= amplitude <= 100:
        raise ValueError("E1 需要 d>=3、幅度为 1 到 100 的整数百分数")
    n = 2*d + 1
    # 四倍扰动使所有权重为整数。每行总权重为 400n。
    return tuple(
        tuple(400 + amplitude * x for x in (4*s, -2*s, -2*s, 3*t, -t, -t, -t))
        + (400,) * (n-7)
        for s, t in product((-1, 1), repeat=2)
    )


def queries(d, num_edges):
    """严格递增的部分和与所有合法正计数向量一一对应。"""
    for ends in combinations(range(1, 2*d + 3), num_edges):
        yield tuple(b-a for a, b in zip((0,) + ends, ends))


def profiles(graph, d, laws):
    """每对输入先跨 W 取最大比值。只存最坏见证，无须保留整张查询表。"""
    # 同一 W 的 64 项共享分母，内层循环只需大整数交叉相乘。
    best = [None] * len(PAIRS)
    n_queries = 0
    for counts in queries(d, len(EDGES[graph])):
        nums, _ = table3(graph, counts, d, laws)
        n_queries += 1
        for p, (i, j) in enumerate(PAIRS):
            if nums[i] > nums[j]:
                i, j = j, i
            lo, hi = nums[i], nums[j]
            old = best[p]
            if old is None or hi * old[1] > old[0] * lo:
                best[p] = hi, lo, counts, i, j
    if n_queries != comb(2*d + 2, len(EDGES[graph])) or not n_queries:
        raise ArithmeticError("E1 查询数量不符")
    records = [Witness(Fraction(hi, lo), counts, INPUTS[i], INPUTS[j])
               for hi, lo, counts, i, j in best]
    records.sort(key=lambda rec: rec.ratio, reverse=True)
    # 恒等编码时没有异输入碰撞，给出合法的自配对见证。
    records.append(Witness(Fraction(1), (1,) * len(EDGES[graph]), INPUTS[0], INPUTS[0]))
    return records, n_queries


def candidates(mode, bits):
    """同一角色只选一个分区，且该分区对所有事后查询完全相同。"""
    if bits == 0:
        choices = [(0, 0, 0, 0)]
    elif bits == 1:
        # 重命名消息使首个输入总发 0。包含常数分区，共 8 种。
        choices = [(0,) + rest for rest in product(range(2), repeat=3)]
    elif bits == 2:
        # 恒等分区细化其余所有分区，各单元直径为零，已达全局最优。
        choices = [(0, 1, 2, 3)]
    else:
        raise ValueError("E1 的位数只能取 0、1、2")
    roles = ROLES[mode]
    for encoders in product(choices, repeat=max(roles)+1):
        yield tuple(encoders[r] for r in roles)


def optimize(records, mode, bits):
    """按比值从大到小找首对同消息输入。并列最优时保留字典序最小分区。"""
    optimum = None
    for tested, maps in enumerate(candidates(mode, bits), 1):
        p, q, r = maps
        for rec in records:
            a, b, c = rec.low
            x, y, z = rec.high
            if p[a] == p[x] and q[b] == q[y] and r[c] == r[z]:
                if optimum is None or rec.ratio < optimum[0].ratio:
                    optimum = rec, maps
                break
        else:
            raise ArithmeticError("缺少自配对见证")
    return optimum[0], optimum[1], tested


def _encode(value):
    return json.dumps(value, separators=(",", ":"))


def _unit(job):
    graph, d, amplitude, tolerances = job
    if graph not in ("P3", "K3"):
        raise ValueError("E1 只支持 P3、K3")
    records, n_queries = profiles(graph, d, alphabet(d, amplitude))
    minima, thresholds = [], []
    for mode in ROLES:
        if graph == "K3" and mode == "center_leaf":
            continue
        key = dict(graph=graph, d=d, amplitude=amplitude, mode=mode)
        errors = []
        for bits in (0, 1, 2):
            rec, maps, tested = optimize(records, mode, bits)
            # 同消息单元真值区间 [L,H] 的最优输出为 2LH/(L+H)。
            error = (rec.ratio - 1) / (rec.ratio + 1)
            errors.append(error)
            minima.append(dict(
                **key, bits=bits, error=float(error), error_exact=str(error),
                ratio=float(rec.ratio), ratio_exact=str(rec.ratio), partitions=_encode(maps),
                witness_counts=_encode(rec.counts), witness_low=_encode(rec.low),
                witness_high=_encode(rec.high), queries=n_queries, inputs=len(INPUTS),
                candidates=tested,
            ))
        if not errors[0] >= errors[1] >= errors[2] == 0:
            raise ArithmeticError("E1 误差不满足位数单调性或恒等编码未达零误差")
        for text in tolerances:
            rho = Fraction(str(text))
            if not 0 <= rho < 1:
                raise ValueError("E1 相对误差阈值必须落在 [0,1)")
            bits = next(b for b, err in enumerate(errors) if err <= rho)
            thresholds.append(dict(**key, tolerance=str(text), min_bits=bits))
    return minima, thresholds


def run(cfg, out):
    jobs = [(g, d, a, tuple(cfg["tolerances"]))
            for g, d, a in product(cfg["graphs"], cfg["d"], cfg["amplitudes"])]
    units = resume_units("E1", jobs, _unit, out, cfg["workers"])
    write_csv(out / "minimax.csv", (row for minima, _ in units for row in minima))
    write_csv(out / "min_bits.csv", (row for _, thresholds in units for row in thresholds))
