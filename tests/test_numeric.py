"""仅当用户在服务器手动调用 unittest 时执行。本文件无 GPU 依赖。"""
import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from gs.data import dataset, sample_laws, FAMILIES
from gs.exact import readout
from gs.graphs import EDGES, size
from gs.metrics import evaluate
from gs.targets import Oracle


class OracleTests(unittest.TestCase):
    def test_integer_float_agreement(self):
        for graph in EDGES:
            d = 8
            w = [[1]*len(EDGES[graph]), [3, 2]+[1]*(len(EDGES[graph])-2)]
            weights = [[1, v+2, 1, 0, 3] for v in range(size(graph))]
            p = np.array(weights, dtype=np.float64)
            p /= p.sum(1, keepdims=True)
            oracle = Oracle(graph,d,w)
            got = oracle.log_f(np.stack([p,p[:,::-1]]), [0,1])
            for i, counts in enumerate(w):
                f = readout(graph, counts, d, weights)
                expected = math.log(f.numerator)-math.log(f.denominator)
                np.testing.assert_allclose(got[:,i], expected, rtol=0, atol=1.e-10)

    def test_large_order(self):
        for graph, w in (("P3",[129,1]), ("K3",[128,1,1])):
            integer = [[1], [1], [1]]
            result = readout(graph, w, 64, integer)
            y = Oracle(graph,64,[w]).log_f(np.ones((1,3,1)),[0])
            self.assertAlmostEqual(float(y[0,0]), math.log(result.numerator), places=9)

    def test_invalid_counts(self):
        for w in ([[1,0]], [[18,1]], [[1.5,2]], [[3]], [[2**63-1, 4]]):
            with self.assertRaises(ValueError):
                Oracle("P3", 8, w)


class DatasetTests(unittest.TestCase):
    def test_laws(self):
        for family in FAMILIES:
            p = sample_laws(family, 12, 3, 17, np.random.default_rng(22))
            self.assertTrue(np.isfinite(p).all() and (p>=0).all())
            np.testing.assert_allclose(p.sum(-1),1.,atol=1.e-13)
            if family == "matched":
                for s in range(1,4):
                    sums = (p**s).sum(-1)
                    np.testing.assert_allclose(sums[::2],sums[1::2],atol=1.e-13)
            if family == "box":
                self.assertLessEqual(np.max(abs(17*p-1)),.3000000001)

    def test_cache_and_splits(self):
        config = dict(data_seed=777, train_rows=16,valid_rows=8,test_rows=4,
                      query_cap=100, repeats=8)
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            data = dataset(folder,"P3",8,"mixture",config)
            self.assertEqual(len(data["w"]),153)
            self.assertTrue((data["flags"][data["train_ids"]]==0).all())
            self.assertTrue((data["flags"][data["valid_ids"]]==1).all())
            self.assertTrue((data["test_ids"]==np.arange(153)).all())
            again = dataset(folder,"P3",8,"mixture",config)
            for key in data:
                np.testing.assert_array_equal(data[key],again[key])
            with self.assertRaises(RuntimeError):
                dataset(folder,"P3",8,"matched",config)
            with (folder/"data.npz").open("ab") as f:
                f.write(b"intentional test corruption")
            with self.assertRaises(RuntimeError):
                dataset(folder,"P3",8,"mixture",config)

    def test_worst_tuple(self):
        a = dict(w=np.array([[1,3],[2,2]]),seen=np.array([True,False]),flags=np.array([0,2]))
        e,m = evaluate(np.log1p([[0.,-.02],[0.,0.]]),a,.01)
        self.assertAlmostEqual(e[0,1],.02)
        self.assertEqual(m["all"]["point_pass"],.75)
        self.assertEqual(m["all"]["tuple_pass"],.5)
        self.assertEqual(m["seen"]["tuple_pass"],1.)


if __name__ == "__main__":
    unittest.main()
