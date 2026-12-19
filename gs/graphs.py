"""固定粗图，按三步行走中的事件相等模式压缩计数。只依赖 Python 标准库。"""
from collections import Counter
from functools import lru_cache
from itertools import product
from math import prod


def cycle(k):
    return tuple((i, i + 1) for i in range(k - 1)) + ((0, k - 1),)


EDGES = {
    "P3": ((0, 1), (0, 2)),
    "K3": ((0, 1), (0, 2), (1, 2)),
    "C4": cycle(4), "C5": cycle(5), "C7": cycle(7),
    "K33": tuple((i, j) for i in (0, 3, 4) for j in (1, 2, 5)),
    "prism": ((0, 1), (0, 2), (1, 2), (3, 4), (3, 5), (4, 5),
              (0, 3), (1, 4), (2, 5)),
    "triangle_leaves": ((0, 1), (0, 2), (1, 2), (0, 3), (0, 4)),
}


def size(graph):
    return 1 + max(max(edge) for edge in EDGES[graph])


def roles(graph):
    """只用静态图中每个点的度和三角形覆盖标记。角色编码器不读取实际计数。"""
    neighbors = [set() for _ in range(size(graph))]
    for i, j in EDGES[graph]:
        neighbors[i].add(j)
        neighbors[j].add(i)
    keys = [(len(ns), any(ns & neighbors[v] for v in ns)) for ns in neighbors]
    labels = sorted(set(keys))
    return [labels.index(key) for key in keys]


@lru_cache(maxsize=None)
def patterns(graph):
    """同一条粗边可含多个真实事件。往返重用同一事件时，两端抽样也必须重用。

    先枚举三条有向粗边。再给每条粗边上的不同事件按首次出现顺序编号。
    每个模式记录 (边号, 已用编号数)，实际重数由 W 在下一步给出。
    """
    adj = [[] for _ in range(size(graph))]
    for i, (u, v) in enumerate(EDGES[graph]):
        adj[u].append((v, i))
        adj[v].append((u, i))
    terms = Counter()
    for a in range(len(adj)):
        for b, e in adj[a]:
            for c, f in adj[b]:
                for z, h in adj[c]:
                    edge_ids = (e, f, h)
                    for ids in product(range(1), range(2), range(3)):
                        used = Counter()
                        factors = []
                        for edge, event in zip(edge_ids, ids):
                            if event > used[edge]:
                                break
                            if event == used[edge]:
                                factors.append((edge, event))
                                used[edge] += 1
                        else:
                            x, y, w = zip(edge_ids, ids)
                            kinds = ["one"] * len(adj)
                            if a == z:
                                kinds[a] = "return"
                            else:
                                kinds[a] = kinds[z] = "center"
                            for v, lft, rgt in ((b, x, y), (c, y, w)):
                                if lft == rgt:
                                    continue
                                if v in (a, z):
                                    chosen = x if v == a else w
                                    kinds[v] = "linked" if chosen in (lft, rgt) else "extra"
                                else:
                                    kinds[v] = "eq"
                            terms[tuple(kinds), tuple(sorted(factors))] += 1
    return tuple((kinds, factors, copies) for (kinds, factors), copies in terms.items())


def compile_walks(graph, counts):
    """把各个三步模式展开成整数重数。独立于块内概率，可对所有输入复用。"""
    if len(counts) != len(EDGES[graph]) or any(w < 1 or int(w) != w for w in counts):
        raise ValueError("每条粗边都需要一个正整数计数")
    counts = tuple(map(int, counts))
    degrees = [0] * size(graph)
    for (u, v), w in zip(EDGES[graph], counts):
        degrees[u] += w
        degrees[v] += w
    cases = Counter()
    for kinds, factors, copies in patterns(graph):
        weight = copies * prod(counts[i] - j for i, j in factors)
        if weight:
            cases[kinds] += weight
    return tuple(degrees), dict(cases)
