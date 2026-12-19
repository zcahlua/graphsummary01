#!/usr/bin/env python3
"""单卡服务器入口。不提供命令时只显示帮助，绝不自动启动实验。"""
import argparse
import json
import os
import platform
from itertools import groupby
from pathlib import Path

from gs.io_utils import digest, exclusive, read_json, signature, write_json
from gs.plan import AXES, condition, jobs, job_id, validate

ROOT = Path(__file__).resolve().parent


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", nargs="?", choices=("plan","check","e1","e2","e3","e4","report","plot"))
    p.add_argument("--config", type=Path, default=ROOT/"configs/rtx5090.json")
    p.add_argument("--out", type=Path, default=ROOT/"outputs")
    p.add_argument("--profile", default="pilot")
    p.add_argument("--prepare-only", action="store_true", help="只在 CPU 生成 E3/E4 标签与缓存")
    p.add_argument("--core", action="store_true", help="只选 shared、role、independent")
    for key in AXES:
        p.add_argument("--"+key, type=int if key in ("d","hidden","seed","width") else str)
    p.add_argument("--workers", type=int, help="仅用于 E1/E2")
    return p


def source_id():
    files = [ROOT/"run.py", *sorted((ROOT/"gs").glob("*.py"))]
    return signature({str(f.relative_to(ROOT)):digest(f) for f in files})


def details(cfg, stage, args):
    if stage in ("e1","e2"):
        selected = {k:v for k,v in cfg[stage].items() if k != "workers"}
    else:
        selected = {k:cfg[k] for k in ("modes","data","training")}
        selected.update(grid=cfg["profiles"][args.profile], families=cfg["families"][stage])
    return {"stage":stage, "settings":selected, "code_sha256":source_id()}


def register(folder, meta):
    file = folder/"manifest.json"
    if file.exists():
        if read_json(file) != meta:
            raise RuntimeError(f"{folder} 的源码或配置已经改变。请恢复原包或指定新 --out")
    else:
        if any(entry.name != ".lock" for entry in folder.iterdir()):
            raise RuntimeError(f"{folder} 已有文件但缺少 manifest.json，请换用新 --out")
        write_json(file, meta)


def all_jobs(cfg, stage, args):
    import copy
    complete = copy.copy(args)
    for key in AXES:
        setattr(complete, key, None)
    complete.core = False
    return list(jobs(cfg, stage, complete))


def use_cpu():
    # 避免小矩阵使用过多 BLAS 线程，E1/E2 有独立进程数选项。
    for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"


def neural(cfg, args, selected, folder):
    from gs.data import dataset
    from contextlib import nullcontext
    import numpy as np
    if args.prepare_only:
        lock = nullcontext()
    else:
        from gs.device import probe, gpu_lock, training_setup
        from gs.train import BatchData, fit
        lock = gpu_lock()
    with lock:
        if not args.prepare_only:
            info = probe()
            training_setup()
            info.update(system=platform.system(), settings=cfg["training"])
            # 同一网格不混用不同 PyTorch/CUDA 版本。换物理卡时保留本次设备记录。
            env = folder/"runtime.json"
            if env.exists():
                old = read_json(env)
                if any(old[k] != info[k] for k in ("torch","cuda","numpy")):
                    raise RuntimeError("运行库版本改变，请新建 --out 以保护已有结果")
            write_json(env, info)
            print("单卡环境", json.dumps(info, ensure_ascii=False), flush=True)
        number = 0
        for label, sub in groupby(selected, key=condition):
            runs = list(sub)
            first = runs[0]
            cache = folder/label
            print(f"[数据] {cache}", flush=True)
            data = dataset(cache, first["graph"], first["d"], first["family"], cfg["data"])
            if args.prepare_only:
                print(f"[缓存] {len(data['w'])} 种计数，NumPy {np.__version__}", flush=True)
                continue
            data_sha = read_json(cache/"data.json")["sha256"]
            batch = BatchData(data, first["graph"], first["d"])
            for run in runs:
                number += 1
                print(f"[{number}/{len(selected)}] {job_id(run)}", flush=True)
                fit(folder/job_id(run), run, cfg["training"], batch, data, data_sha)
            del batch, data


def main():
    p = parser()
    args = p.parse_args()
    if args.action is None:
        p.print_help()
        return
    if not __debug__:
        p.error("请保留断言，关闭 -O 和 PYTHONOPTIMIZE")
    use_cpu()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    stage = args.action
    cfg = read_json(args.config)
    validate(cfg)
    if args.profile not in cfg["profiles"]:
        p.error(f"未知 profile，可选 {list(cfg['profiles'])}")
    if args.prepare_only and stage not in ("e3","e4"):
        p.error("--prepare-only 仅适用于 e3 或 e4")
    if args.workers is not None and (args.workers < 1 or stage not in ("e1","e2")):
        p.error("--workers 仅适用于 e1/e2，要求正整数")
    if (args.core or any(getattr(args,k) is not None for k in AXES)) and stage not in ("e3","e4","plan"):
        p.error("模型/数据筛选仅适用于 plan/e3/e4，E1/E2 请修改 JSON")
    if stage == "plan":
        for key, axis in (("e1","amplitudes"),("e2","backgrounds")):
            grid = cfg[key]
            print(key, "CPU units:",len(grid["graphs"])*len(grid["d"])*len(grid[axis]))
        for key in ("e3","e4"):
            selected = list(jobs(cfg,key,args))
            print(key, args.profile, "datasets:", len({condition(r) for r in selected}),
                  "training runs:",len(selected),"total steps:",len(selected)*cfg["training"]["steps"])
        return
    if stage == "check":
        from gs.device import probe
        print(json.dumps(probe(), indent=2, ensure_ascii=False))
        return
    if stage in ("report","plot"):
        from gs.report import summarize_stage
        for key in ("e3","e4"):
            folder = args.out/args.profile/key
            if (folder/"manifest.json").exists():
                with exclusive(folder/".lock"):
                    register(folder,details(cfg,key,args))
                    summarize_stage(folder,all_jobs(cfg,key,args))
        if stage == "plot":
            from gs.figures import plot_all
            plot_all(args.out, args.profile)
        return
    if stage in ("e1","e2"):
        from gs import e1, e2
        folder = args.out/stage
        with exclusive(folder/".lock"):
            register(folder,details(cfg,stage,args))
            settings = dict(cfg[stage])
            if args.workers is not None:
                settings["workers"] = args.workers
            (e1 if stage == "e1" else e2).run(settings,folder)
        return
    selected = list(jobs(cfg,stage,args))
    if not selected:
        p.error("没有符合条件的训练任务，请检查筛选项以及对应的 profile")
    folder = args.out/args.profile/stage
    with exclusive(folder/".lock"):
        register(folder,details(cfg,stage,args))
        neural(cfg,args,selected,folder)
        if not args.prepare_only:
            from gs.report import summarize_stage
            summarize_stage(folder,all_jobs(cfg,stage,args))


if __name__ == "__main__":
    main()
