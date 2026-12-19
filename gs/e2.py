"""E2：匹配低阶幂和的输入对在不同支撑图、查询和背景下的读出差异。"""

import json
from collections import defaultdict
from itertools import product

from .exact import query, readout, resume_units
from .graphs import EDGES, size
from .io_utils import write_csv


# 按二进制 1 的个数奇偶划分 0..15。两组总权重均为 60，零权重合法。
MINUS = (1, 2, 4, 7, 8, 11, 13, 14)
PLUS = (0, 3, 5, 6, 9, 10, 12, 15)
BACKGROUNDS = {"point": (1,), "mixed": (1, 2, 3)}


def _unit(job):
    graph, d, background, weights = job
    if type(d) is not int or d < 4:
        raise ValueError("E2 需要 n=2d+1 至少容纳 8 个坐标")
    if not weights or any(type(w) is not int or w < 1 for w in weights):
        raise ValueError("E2 扫描重数应为非空正整数列")
    tail = (BACKGROUNDS[background],) * (size(graph) - 2)
    rows = []
    for w1, w2 in product(weights, repeat=2):
        # 按 EDGES 固定次序改变前两条边。K33 与 prism 的前两条均为 01、02。
        counts = (w1, w2) + (1,) * (len(EDGES[graph]) - 2)
        if sum(counts) > 2*d + 2:
            continue
        degrees, _ = query(graph, counts, d)
        base = readout(graph, counts, d, (MINUS, MINUS) + tail)
        for change, left in (("one", MINUS), ("both", PLUS)):
            changed = readout(graph, counts, d, (left, PLUS) + tail)
            # 保留有向比值。单个共同答案的最坏相对误差与比值方向无关。
            ratio = changed / base
            error = abs(ratio - 1) / (ratio + 1)
            rows.append(dict(
                graph=graph, d=d, w1=w1, w2=w2, background=background,
                counts=json.dumps(counts, separators=(",", ":")),
                degrees=json.dumps(degrees, separators=(",", ":")), change=change,
                ratio=float(ratio), ratio_exact=str(ratio), error=float(error),
                error_exact=str(error), obstruction_1pct=int(100 * error > 1),
            ))
    if not rows:
        raise ValueError(f"{graph} d={d} 扫描范围内没有合法查询")
    return rows


def matched_rows(rows):
    """逐项核对立方图的标号度向量。即使度数多重集合相同也不能调换标签。"""
    def collect(graph):
        table = {}
        for row in rows:
            if row["graph"] != graph:
                continue
            key = tuple(row[k] for k in ("d", "w1", "w2", "background", "change"))
            if key in table:
                raise ValueError(f"{graph} 存在重复条件 {key}")
            table[key] = row
        return table

    left, right = collect("K33"), collect("prism")
    if not left or left.keys() != right.keys():
        raise ValueError("K33、prism 的有效扫描条件没有一一对应")
    for key, a in left.items():
        b = right[key]
        if a["degrees"] != b["degrees"]:
            raise ArithmeticError(f"K33、prism 标号度向量不同 {key}")
        d, w1, w2, background, change = key
        yield dict(d=d, w1=w1, w2=w2, background=background,
                   degrees=a["degrees"], change=change,
                   ratio_K33=a["ratio"], ratio_prism=b["ratio"],
                   error_K33=a["error"], error_prism=b["error"],
                   obstruction_K33=a["obstruction_1pct"],
                   obstruction_prism=b["obstruction_1pct"])


def run(cfg, out):
    for k in range(4):
        if sum(x**k for x in MINUS) != sum(x**k for x in PLUS):
            raise ArithmeticError(f"Prouhet 输入对的 {k} 阶幂和不匹配")
    jobs = [(g, d, b, tuple(cfg["weights"]))
            for g, d, b in product(cfg["graphs"], cfg["d"], cfg["backgrounds"])]
    units = resume_units("E2", jobs, _unit, out, cfg["workers"])
    rows = [row for unit in units for row in unit]
    write_csv(out / "ratios.csv", rows)
    # 只在本次扫描中合法的赋权上计数，不把跳过的赋权算作成功。
    groups = defaultdict(list)
    for row in rows:
        groups[row["graph"],row["d"],row["background"],row["change"]].append(row)
    summary = []
    for (graph,d,background,change), group in groups.items():
        hit = sum(r["obstruction_1pct"] for r in group)
        summary.append(dict(graph=graph,d=d,background=background,change=change,
                            valid_queries=len(group), obstructions=hit,
                            obstruction_fraction=hit/len(group),
                            max_pair_error=max(r["error"] for r in group)))
    write_csv(out / "summary.csv", summary)
    if {"K33", "prism"}.issubset(cfg["graphs"]):
        write_csv(out / "matched.csv", matched_rows(rows))
