"""服务器端 CPU 自检。仅依赖标准库和包内的精确实现。"""

import csv
import json
import unittest
from collections import Counter
from fractions import Fraction
from itertools import product
from math import comb
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from gs import e1, e2
from gs.exact import readout, table3
from gs.graphs import EDGES


def direct_mean(graph, counts, d, laws):
    """逐一枚举细图，按实际边做三次聚合。与行走分类和局部公式独立。"""
    events = [edge for edge, n in zip(EDGES[graph], counts) for _ in range(n)]
    choices = [range(len(laws[v])) for edge in events for v in edge]
    numerator, denominator = 0, 0
    for selection in product(*choices):
        edges, degree, weight = [], Counter(), 1
        for k, (u, v) in enumerate(events):
            x, y = selection[2*k:2*k+2]
            weight *= laws[u][x] * laws[v][y]
            i, j = (u, x), (v, y)
            edges.append((i, j))
            degree[i] += 1
            degree[j] += 1
        initial = {i: value**d for i, value in degree.items()}
        h = initial
        for _ in range(3):
            agg = Counter()
            for i, j in edges:
                agg[i] += h[j]
                agg[j] += h[i]
            h = agg
        numerator += weight * sum(value * h[i] for i, value in initial.items())
        denominator += weight
    return Fraction(numerator, denominator)


class ExactReadoutTests(unittest.TestCase):
    def test_direct_mean(self):
        # 覆盖平行事件、重用事件、三角返回、相同权重的不同细点与零权重。
        cases = [
            ("P3", (2, 1), ((1, 3), (2, 2), (1, 0))),
            ("K3", (3, 1, 1), ((1, 1), (2, 3), (2, 5))),
            ("C4", (1, 1, 1, 1), ((3, 2), (1, 1), (1, 2), (2, 1))),
            ("triangle_leaves", (1, 1, 1, 1, 1), ((1, 2), (1, 3), (2, 2), (1,), (1,))),
        ]
        for graph, counts, laws in cases:
            for d in (2, 3):
                with self.subTest(graph=graph, d=d):
                    self.assertEqual(readout(graph, counts, d, laws),
                                     direct_mean(graph, counts, d, laws))

    def test_guards(self):
        point = ((1,),) * 3
        for counts, laws in [((6, 1), point), ((0, 2), point), ((1, 1), point[:2]),
                             ((1, 1), ((0,),) * 3), ((1, 1), ((1,) * 6,) * 3),
                             ((1, 1), ((-1, 2),) * 3)]:
            with self.assertRaises(ValueError):
                readout("P3", counts, 2, laws)

    def test_common_denominator(self):
        laws = e1.alphabet(3, 10)
        self.assertEqual(laws[1], (360, 420, 420, 430, 390, 390, 390))
        self.assertEqual({sum(w) for w in laws}, {2800})
        for graph, counts in (("P3", (5, 3)), ("K3", (2, 4, 1))):
            nums, den = table3(graph, counts, 3, laws)
            self.assertEqual(len(nums), 64)
            for num, ids in zip(nums, e1.INPUTS):
                assignment = tuple(laws[j] for j in ids)
                self.assertEqual(Fraction(num, den), readout(graph, counts, 3, assignment))


class PartitionTests(unittest.TestCase):
    def test_queries(self):
        for k in (2, 3):
            expected = {w for w in product(range(1, 9), repeat=k) if sum(w) <= 8}
            queries = list(e1.queries(3, k))
            self.assertEqual(len(queries), comb(8, k))
            self.assertEqual(set(queries), expected)

    def test_threshold_and_resume(self):
        # 用恰好位于边界上的有理阈值检查 <= 判定，避免依赖浮点字符串舍入。
        rows, _ = e1.profiles("P3", 3, e1.alphabet(3, 30))
        zero = (rows[0].ratio - 1) / (rows[0].ratio + 1)
        cfg = dict(d=[3], graphs=["P3"], amplitudes=[30], tolerances=[str(zero)], workers=1)
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            e1.run(cfg, out)
            with (out / "min_bits.csv").open(encoding="utf-8", newline="") as f:
                table = list(csv.DictReader(f))
            self.assertEqual([r["min_bits"] for r in table], ["0"] * 3)
            original = (out / "minimax.csv").read_bytes()
            with patch.object(e1, "_unit", side_effect=AssertionError("已完成任务不应重算")):
                e1.run(cfg, out)
            self.assertEqual(original, (out / "minimax.csv").read_bytes())
            checkpoint = next((out / "units").glob("*.json"))
            data = json.loads(checkpoint.read_text(encoding="utf-8"))
            data["result"][0][0]["bits"] = 8
            checkpoint.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaises(ValueError):
                e1.run(cfg, out)

    def test_optimizer_against_message_cells(self):
        # 直接把输入装入消息单元，逐 W 检查每个单元的最大值和最小值。
        # 此处不使用 profiles 的输入对扫描或 candidates 的分区生成器。
        laws = e1.alphabet(3, 30)
        records, n_queries = e1.profiles("P3", 3, laws)
        rows = {w: table3("P3", w, 3, laws)[0] for w in e1.queries(3, 2)}
        self.assertEqual(n_queries, len(rows))

        def worst(masks):
            groups = {}
            for i, ids in enumerate(e1.INPUTS):
                msg = tuple((mask >> x) & 1 for mask, x in zip(masks, ids))
                groups.setdefault(msg, []).append(i)
            result = Fraction(1)
            for scores in rows.values():
                for cell in groups.values():
                    values = [scores[i] for i in cell]
                    result = max(result, Fraction(max(values), min(values)))
            return result

        # 令第 3 号输入固定发 0，枚举其余三位掩码，覆盖所有无标号二分区。
        masks = list(product(range(8), repeat=3))
        for mode, keep in [
            ("shared", lambda x, y, z: x == y == z),
            ("center_leaf", lambda x, y, z: y == z),
            ("independent", lambda x, y, z: True),
        ]:
            with self.subTest(mode=mode):
                admissible = [m for m in masks if keep(*m)]
                for bits, reference in [(0, worst((0, 0, 0))),
                                        (1, min(map(worst, admissible))), (2, Fraction(1))]:
                    rec, maps, tested = e1.optimize(records, mode, bits)
                    self.assertEqual(tested, len(admissible) if bits == 1 else 1)
                    self.assertEqual(rec.ratio, reference)
                    self.assertTrue(all(p[x] == p[y] for p, x, y in zip(maps, rec.low, rec.high)))
                    scores = rows[rec.counts]
                    self.assertEqual(rec.ratio, Fraction(scores[e1.INPUTS.index(rec.high)],
                                                         scores[e1.INPUTS.index(rec.low)]))


class MatchedTests(unittest.TestCase):
    def test_reference_pair(self):
        # 已有工程 C方向_固定标签/验证/finite_graph.json 在 d=10 的四个参考比值。
        references = {
            ("K33", "one"): 1.0327988810418314,
            ("K33", "both"): 1.1723303396696607,
            ("prism", "one"): 1.0229672911645444,
            ("prism", "both"): 1.3189593177833379,
        }
        for k in range(4):
            self.assertEqual(sum(x**k for x in e2.PLUS), sum(x**k for x in e2.MINUS))
        rows = [row for g in ("K33", "prism") for row in e2._unit((g, 10, "point", (10, 4)))]
        self.assertFalse(any(r["w1"] == r["w2"] == 10 for r in rows))
        selected = [r for r in rows if (r["w1"], r["w2"]) == (10, 4)]
        self.assertEqual(len(selected), 4)
        for row in selected:
            self.assertEqual(json.loads(row["degrees"]), [15, 12, 6, 3, 3, 3])
            self.assertAlmostEqual(row["ratio"], references[row["graph"], row["change"]], places=13)
            r = Fraction(row["ratio_exact"])
            self.assertEqual(Fraction(row["error_exact"]), abs(r-1)/(r+1))
            self.assertEqual(row["obstruction_1pct"], int(99*r > 101 or 101*r < 99))
        self.assertEqual(len(list(e2.matched_rows(selected))), 2)
        selected[0]["degrees"] = "[12,15,6,3,3,3]"
        with self.assertRaises(ArithmeticError):
            list(e2.matched_rows(selected))


if __name__ == "__main__":
    unittest.main()
