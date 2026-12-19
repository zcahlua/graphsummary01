"""完整性、数据指纹与结果文件自动检查脚本。"""
import csv
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np

from gs.io_utils import digest, read_json, write_json, verify_result
from gs.plan import AXES, condition, jobs, job_id


def main():
    root_dir = Path(__file__).resolve().parents[1]
    out = root_dir / "outputs"
    cfg = read_json(root_dir / "configs/rtx5090.json")

    e1_units = sorted((out / "e1" / "units").glob("*.json"))
    e2_units = sorted((out / "e2" / "units").glob("*.json"))
    assert len(e1_units) == 16, f"E1 units={len(e1_units)}"
    assert len(e2_units) == 64, f"E2 units={len(e2_units)}"

    summary = {
        "e1_units": len(e1_units),
        "e2_units": len(e2_units),
        "stages": {},
        "figures": [],
    }

    for stage, expected in (("e3", 48), ("e4", 288)):
        stage_dir = out / "pilot" / stage
        cov = read_json(stage_dir / "coverage.json")
        assert cov["planned"] == expected and cov["completed"] == expected and cov["missing"] == []
        training = read_json(stage_dir / "manifest.json")["settings"]["training"]
        args = SimpleNamespace(profile="pilot", core=False, **dict.fromkeys(AXES))
        planned = list(jobs(cfg, stage, args))
        assert len(planned) == expected and len({job_id(r) for r in planned}) == expected
        data_hashes = {}
        peak_alloc_max = 0.0
        peak_res_max = 0.0
        total_train_s = 0.0
        total_test_s = 0.0
        for run in planned:
            c = condition(run)
            cdir = stage_dir / c
            if c not in data_hashes:
                h = digest(cdir / "data.npz")
                assert h == read_json(cdir / "data.json")["sha256"]
                data_hashes[c] = h
            rec = verify_result(stage_dir / job_id(run), run, data_hashes[c], training)
            with np.load(stage_dir / job_id(run) / "test.npz", allow_pickle=False) as z:
                assert np.isfinite(z["relative_error"]).all() and np.isfinite(z["log_difference"]).all()
            assert (stage_dir / job_id(run) / "state.pt").stat().st_size > 0
            peak_alloc_max = max(peak_alloc_max, rec["peak_allocated_mib"])
            peak_res_max = max(peak_res_max, rec["peak_reserved_mib"])
            total_train_s += rec["train_validation_seconds"]
            total_test_s += rec["test_seconds"]

        for name in ("runs.csv", "summary.csv", "paired.csv", "widths.csv"):
            p = stage_dir / name
            assert p.is_file() and p.stat().st_size > 0

        summary["stages"][stage] = {
            "planned": expected,
            "completed": cov["completed"],
            "missing": 0,
            "seeds": cov["seeds"],
            "data_sha256": data_hashes,
            "peak_allocated_mib_max": peak_alloc_max,
            "peak_reserved_mib_max": peak_res_max,
            "sum_train_validation_seconds": total_train_s,
            "sum_test_seconds": total_test_s,
        }

    for p in sorted(out.rglob("*")):
        if p.is_file() and p.suffix in (".pdf", ".png"):
            assert p.stat().st_size > 0
            summary["figures"].append(str(p.relative_to(root_dir)))

    write_json(root_dir / "exp_mgmt/integrity_check.json", summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
