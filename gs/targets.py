"""E3/E4 的条件均值计算，NumPy float64，支持 2 <= d <= 64。

对应项目 C方向_固定标签/验证/finite_graph.py 的局部计数公式。
这里用二项/多项分布的下降阶乘矩批量算同一组期望，不对细图做 Monte Carlo。
精确整数后端独立保留在 exact.py，用于 E1、E2 和交叉核对。
"""
from functools import lru_cache
import numpy as np
from .graphs import EDGES, patterns, size


def shifted_power(base, exponent, q):
    """(base + k)^exponent 在 (k)_j 基底上的系数，按乘一次 (base + k) 更新。"""
    a = np.zeros(q + 1)
    a[0] = 1.0
    diagonal = base + np.arange(q + 1, dtype=np.float64)
    for _ in range(exponent):
        b = a * diagonal
        b[1:] += a[:-1]
        a = b
    return a


@lru_cache(maxsize=8)
def kernels(d):
    q = 2*d + 2
    # row=m. 先扣掉已指定的事件数，剩余 draw 个独立抽样。
    def falling(fixed):
        draw = np.arange(q + 1, dtype=np.float64) - fixed
        result = np.zeros((q + 1, q + 1))
        result[:, 0] = draw >= 0
        for j in range(1, q + 1):
            result[:, j] = result[:, j-1] * np.maximum(0, draw - (j-1))
        return result

    a = shifted_power(1, d, q)
    b = shifted_power(2, d, q)
    c = shifted_power(3, d, q)
    r = shifted_power(2, 2*d, q)
    f1, f2, f3 = (falling(i) for i in (1, 2, 3))
    return (a, f1*a, f2*b, f3*c, f3*a, f2*r, f2)


def local_tables(p, d, with_returns):
    """输入 [B,块数,n]，按局部类型返回 [B,块数,q+1]，最后一轴是关联数 m。"""
    q = 2*d + 2
    a, center, linked, extra3, extra1, diagonal, pair = kernels(d)
    flat = p.reshape(-1, p.shape[-1])
    # 只保留幂和，避免构造 [B,块数,n,q] 大张量。
    sums = np.empty((len(flat), q+1))
    sums[:, 0] = flat.shape[1]
    power = flat.copy()
    for j in range(1, q+1):
        sums[:, j] = power.sum(axis=1)
        if j < q:
            power *= flat
    s2 = sums[:, 2:3]
    table = {
        "eq": np.broadcast_to(s2, sums.shape),
        "center": sums[:, 1:] @ center[:, :q].T,
        "linked": sums[:, 2:] @ linked[:, :q-1].T,
        "extra": sums[:, 3:] @ extra3[:, :q-2].T
                 + np.maximum(s2*sums[:, 1:q-1] - sums[:, 3:], 0) @ extra1[:, :q-2].T,
    }
    if with_returns:
        # 返回同块时两个指定事件互异。端点相同时用 (2+K)^(2d)，
        # 端点不同时按 j+k 分组计算双格多项分布矩，扣除 i=i' 的项。
        off = np.empty((len(flat), q-1))
        for t in range(q-1):
            j = np.arange(max(0, t-d), min(d, t)+1)
            cross = sums[:, j+1] * sums[:, t-j+1] - sums[:, t+2:t+3]
            off[:, t] = np.maximum(cross, 0) @ (a[j] * a[t-j])
        table["return"] = (sums[:, 2:] @ diagonal[:, :q-1].T
                           + off @ pair[:, :q-1].T)
    return {k: v.reshape(len(p), p.shape[1], q+1) for k, v in table.items()}


class Oracle:
    """把 W 的行走重数预编译一次。每个 p 元组可查询不同的多行 W。"""

    def __init__(self, graph, d, counts):
        self.graph, self.d = graph, d
        if not 2 <= d <= 64:
            raise ValueError("批量浮点标签要求 2 <= d <= 64")
        w = np.asarray(counts)
        if (w.ndim != 2 or w.shape[1] != len(EDGES[graph]) or not len(w)
                or not np.issubdtype(w.dtype, np.integer) or np.min(w) < 1 or np.max(w) > 2*d+2
                or np.max(w.sum(1)) > 2*d+2):
            raise ValueError("W 维数、类型或计数预算不合法")
        self.counts = w.astype(np.int64)
        self.degrees = np.zeros((len(w), size(graph)), dtype=np.int64)
        for i, (u, v) in enumerate(EDGES[graph]):
            self.degrees[:, u] += self.counts[:, i]
            self.degrees[:, v] += self.counts[:, i]

        weights = {}
        for kinds, factors, copies in patterns(graph):
            coeff = np.full(len(w), copies, dtype=np.int64)
            for i, offset in factors:
                coeff *= self.counts[:, i] - offset
            if np.any(coeff):
                weights[kinds] = weights.get(kinds, 0) + coeff
        self.has_return = any("return" in ks for ks in weights)
        self.terms = [(tuple((v, k) for v, k in enumerate(ks) if k != "one"), wgt)
                      for ks, wgt in weights.items()]

    def log_f(self, p, query_ids, chunk=128):
        """输出自然对数。逐元组计算，多查询按块广播，不在 GPU 上重复构造标签。"""
        p = np.asarray(p, dtype=np.float64)
        ids = np.asarray(query_ids)
        if (p.ndim != 3 or p.shape[1] != size(self.graph) or not len(p)
                or p.shape[2] > 2*self.d+1 or np.any(p < 0)
                or not np.allclose(p.sum(-1), 1., rtol=0, atol=1e-12)):
            raise ValueError("非法块内概率")
        if ids.ndim == 1:
            ids = np.broadcast_to(ids, (len(p), len(ids)))
        if (ids.ndim != 2 or ids.shape[0] != len(p) or not ids.size
                or not np.issubdtype(ids.dtype, np.integer)
                or ids.min() < 0 or ids.max() >= len(self.counts)):
            raise ValueError("非法查询下标")
        logf = np.empty(ids.shape, dtype=np.float64)
        step = max(1, min(chunk, 200000 // ids.shape[1]))
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            for start in range(0, len(p), step):
                sel = slice(start, start+step)
                qs = ids[sel]
                tabs = local_tables(p[sel], self.d, self.has_return)
                rows = np.arange(len(qs))[:, None]
                total = np.zeros(qs.shape, dtype=np.float64)
                for parts, coef in self.terms:
                    term = coef[qs].astype(np.float64)
                    for v, kind in parts:
                        term *= tabs[kind][rows, v, self.degrees[qs, v]]
                    total += term
                logf[sel] = np.log(total)
        if not np.isfinite(logf).all():
            raise FloatingPointError("标签异常，停止计算")
        return logf
