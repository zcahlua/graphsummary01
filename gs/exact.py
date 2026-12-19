"""E1、E2 共享的 CPU 有理数读出与分任务断点调度。"""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from fractions import Fraction
from functools import lru_cache
from itertools import product
from math import comb, prod
from multiprocessing import get_context

from .graphs import compile_walks
from .io_utils import read_json, signature, write_json


def _law(weights, d):
    """补零不改变期望。合并等权原子前先检查原始长度。"""
    if not 1 <= len(weights) <= 2 * d + 1 or any(
        type(x) is not int or x < 0 for x in weights
    ) or not sum(weights):
        raise ValueError("块权重应为不全为零、长度至多 2d+1 的非负整数列")
    return tuple(sorted(Counter(x for x in weights if x).items()))


_compile = lru_cache(maxsize=512)(compile_walks)


def query(graph, counts, d):
    if type(d) is not int or d < 2:
        raise ValueError("d 应为至少 2 的整数")
    if any(type(c) is not int for c in counts) or sum(counts) > 2 * d + 2:
        raise ValueError("事件重数必须为整数，且总和至多 2d+2")
    return _compile(graph, tuple(counts))


@lru_cache(maxsize=16384)
def _local(hist, m, d, kind):
    """局部期望乘 r**m，其中 r 为该块整数权重之和，m 为事件度数。

    沿用 C方向_固定标签/验证/finite_graph.py 的六种条件情形。
    hist 中每项 (x,a) 表示 a 个不同顶点分别具有权重 x。
    """
    r = sum(x * a for x, a in hist)
    square = sum(x * x * a for x, a in hist)

    def shifted(x, n, offset):
        # 固定若干抽样后，余下 n 次中又有 k 次命中这个顶点。
        return sum(comb(n, k) * x**k * (r-x)**(n-k) * (k+offset)**d
                   for k in range(n+1))

    if kind == "one":
        return r**m
    if kind == "eq":
        return square * r**(m-2)
    if kind == "center":
        return sum(a * x * shifted(x, m-1, 1) for x, a in hist)
    if kind == "linked":
        return sum(a * x*x * shifted(x, m-2, 2) for x, a in hist)
    if kind == "extra":
        return sum(a * x * (x*x * shifted(x, m-3, 3)
                            + (square-x*x) * shifted(x, m-3, 1)) for x, a in hist)
    if kind != "return" or m < 2:
        raise ValueError("三步行走局部类型或事件度数无效")

    # 返回同一个粗块时，起、终对应两个不同的事件。条件于计数后，
    # 有序抽取这两个事件，二者可命中同一细顶点，也可命中不同顶点。
    total = 0
    for x, a in hist:
        for k in range(1, m+1):
            weight = a * comb(m, k) * x**k
            total += weight * (r-x)**(m-k) * (k-1) * k**(2*d+1)
            for y, b in hist:
                copies = b - int(x == y)
                if copies:
                    total += weight * copies * k**(d+1) * sum(
                        comb(m-k, j) * y**j * (r-x-y)**(m-k-j) * j**(d+1)
                        for j in range(1, m-k+1)
                    )
    value, rem = divmod(total, m * (m-1))
    if rem:
        raise ArithmeticError("返回项未能整除有序事件对数")
    return value


def readout(graph, counts, d, laws):
    """精确计算 E[h^T M^3 h | W]。每个块的权重独立归一化。"""
    degrees, cases = query(graph, counts, d)
    if len(laws) != len(degrees):
        raise ValueError("每个粗块应有一个概率向量")
    hist = tuple(_law(w, d) for w in laws)
    den = prod(sum(w)**m for w, m in zip(laws, degrees))
    num = sum(copies * prod(_local(h, m, d, k) for h, m, k in zip(hist, degrees, kinds))
              for kinds, copies in cases.items())
    return Fraction(num, den)


def table3(graph, counts, d, alphabet):
    """按 product(range(len(alphabet)), repeat=3) 返回分子表和唯一公分母。"""
    degrees, cases = query(graph, counts, d)
    if len(degrees) != 3 or not alphabet or len(set(map(sum, alphabet))) != 1:
        raise ValueError("table3 需要三个粗块和总权重相同的非空输入字母表")
    hist = tuple(_law(w, d) for w in alphabet)
    # 每个局部因子只查一次。先把前两维相同的项合并为第三维上的向量。
    lookup = [
        {k: tuple(_local(h, m, d, k) for h in hist) for k in {t[i] for t in cases}}
        for i, m in enumerate(degrees)
    ]
    grouped = {}
    for (a, b, c), copies in cases.items():
        col = grouped.setdefault((a, b), [0] * len(hist))
        for j, value in enumerate(lookup[2][c]):
            col[j] += copies * value
    factors = [(lookup[0][a], lookup[1][b], col) for (a, b), col in grouped.items()]
    nums = []
    for i, j in product(range(len(hist)), repeat=2):
        row = [0] * len(hist)
        for left, right, col in factors:
            scale = left[i] * right[j]
            for k, value in enumerate(col):
                row[k] += scale * value
        nums.extend(row)
    return nums, sum(alphabet[0])**sum(degrees)


def resume_units(name, jobs, compute, out, workers):
    """工作进程只计算。主进程原子保存各单元，最后按原始顺序汇总。"""
    if type(workers) is not int or workers < 1 or not jobs:
        raise ValueError(f"{name} 需要正整数 workers 和非空任务列表")
    paths = [out / "units" / f"{i:04d}_{signature(job)[:16]}.json"
             for i, job in enumerate(jobs)]
    done = {}
    todo = []
    for i, path in enumerate(paths):
        if not path.exists():
            todo.append(i)
            continue
        obj = read_json(path)
        if (signature(obj["job"]) != signature(jobs[i])
                or obj["signature"] != signature([jobs[i], obj["result"]])):
            raise ValueError(f"断点与任务不符或已损坏，请检查 {path}")
        done[i] = obj["result"]
    print(f"{name} 恢复 {len(done)}/{len(jobs)} 个单元", flush=True)

    def save(i, result):
        write_json(paths[i], {"job": jobs[i], "result": result,
                              "signature": signature([jobs[i], result])})
        done[i] = result
        print(f"{name} 完成 {len(done)}/{len(jobs)}  {jobs[i][:3]}", flush=True)

    if workers == 1 or len(todo) <= 1:
        for i in todo:
            save(i, compute(jobs[i]))
    else:
        with ProcessPoolExecutor(max_workers=min(workers, len(todo)),
                                 mp_context=get_context("spawn")) as pool:
            pending = {pool.submit(compute, jobs[i]): i for i in todo}
            for future in as_completed(pending):
                save(pending[future], future.result())
    return [done[i] for i in range(len(jobs))]
