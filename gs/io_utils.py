"""原子落盘和轻量文件锁。临时文件与目标放在同一分区。"""
import csv
import hashlib
import json
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def atomic(path, binary=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    kwargs = {} if binary else {"encoding": "utf-8", "newline": ""}
    f = tempfile.NamedTemporaryFile(mode="wb" if binary else "w", dir=path.parent,
                                    prefix="." + path.name + ".", delete=False, **kwargs)
    try:
        with f:
            yield f
            f.flush()
            os.fsync(f.fileno())
        os.replace(f.name, path)
    finally:
        Path(f.name).unlink(missing_ok=True)


def write_json(path, obj):
    with atomic(path) as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def read_json(path):
    with Path(path).open(encoding="utf-8") as f:
        return json.load(f)


def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        raise ValueError(f"空表无法写入 {path}")
    with atomic(path) as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def signature(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


@contextmanager
def exclusive(path):
    """同一份输出只允许一个进程写入。退出时系统自动释放锁。"""
    import fcntl
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"已有任务持锁 {path}，请检查正在运行的进程") from exc
        yield


def verify_result(folder, run, dataset_sha, training=None):
    """跳过已完成任务与离线报告前都执行相同的完整性检查。"""
    rec = read_json(folder / "metrics.json")
    if (rec["data_sha256"] != dataset_sha or rec["run"] != run
            or training is not None and rec["training"] != training):
        raise RuntimeError(f"结果和请求条件不一致 {folder}")
    if set(rec["metrics"]) != {"seen", "heldout", "all", "skew_top10"}:
        raise RuntimeError(f"评估分组不完整 {folder}")
    for name in ("test.npz", "state.pt", "history.csv"):
        if not (folder/name).is_file() or digest(folder/name) != rec["hashes"][name]:
            raise RuntimeError(f"结果缺失或校验失败 {folder/name}")
    return rec
