"""清单和汇总契约。纯标准库，不触发训练。"""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from gs.plan import AXES, jobs, job_id, validate
from gs.io_utils import read_json, write_json, digest, verify_result


class PlanTests(unittest.TestCase):
    def test_standard_grid(self):
        cfg = read_json(Path(__file__).resolve().parents[1]/"configs"/"rtx5090.json")
        validate(cfg)
        args = SimpleNamespace(profile="pilot",core=True,**dict.fromkeys(AXES))
        self.assertEqual(len(list(jobs(cfg,"e3",args))),27)
        args.core = False
        for stage,count in (("e3",48),("e4",288)):
            grid = list(jobs(cfg,stage,args))
            self.assertEqual(len(grid),count)
            self.assertEqual(len({job_id(r) for r in grid}),count)

    def test_incomplete_output(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            hashes = {}
            for name in ("history.csv","test.npz","state.pt"):
                (path/name).write_bytes(name.encode())
                hashes[name] = digest(path/name)
            write_json(path/"metrics.json", dict(run={}, data_sha256="a", hashes=hashes,
                       metrics=dict.fromkeys(["all","heldout","seen","skew_top10"])))
            verify_result(path,{}, "a")
            (path/"test.npz").write_bytes(b"corrupt")
            with self.assertRaises(RuntimeError):
                verify_result(path,{}, "a")


if __name__ == "__main__":
    unittest.main()
