"""纯标准库的静态任务清单。列出任务时不初始化 GPU，也不构造数据。"""
from itertools import product
from math import comb
from .graphs import EDGES

CORE = ("shared", "role", "independent")
ALL = CORE + ("matched_shared", "powers", "full")
AXES = ("graph", "d", "family", "hidden", "width", "seed", "mode")


def validate(cfg):
    def require(test, message):
        if not test:
            raise ValueError(message)

    def positive(source, names):
        for s in names:
            require(type(source[s]) is int and source[s] > 0, f"需要正整数 {s}")

    def unique(values):
        require(isinstance(values, list) and values and len(set(values)) == len(values),
                f"网格必须是非空、无重复的列表 {values}")

    for stage in ("e1", "e2"):
        for key, val in cfg[stage].items():
            if key != "workers":
                unique(val)
        positive(cfg[stage], ["workers"])
        require(set(cfg[stage]["graphs"]) <= set(EDGES), "不支持的图")
    require(set(cfg["e1"]["graphs"]) <= {"P3","K3"}, "E1 只支持 P3、K3")
    data, train = cfg["data"], cfg["training"]
    positive(data, ["train_rows","valid_rows","test_rows","repeats","query_cap"])
    positive(train, ["batch_size","eval_batch","steps","eval_every"])
    require(0 < train["threshold"] < 1 and train["lr"] > 0 and train["decay"] >= 0,
            "请核对相对误差阈值和学习率")
    require(data["query_cap"] >= 10 and data["data_seed"] >= 0, "请核对查询上限或数据种子")
    unique(cfg["modes"])
    require(set(cfg["modes"]) <= set(ALL), "未知编码模型")
    for stage in ("e3","e4"):
        fam = cfg["families"][stage]
        unique(fam)
        require(set(fam) <= {"mixture","dir01","dir1","dir10","box","multiscale","matched"},
                "未知输入族")
        if "matched" in fam:
            require(all(data[k] % 2 == 0 for k in ("train_rows","valid_rows","test_rows")),
                    "matched 输入需要偶数个元组")
    for profile in cfg["profiles"].values():
        for key in ("graphs","d","hidden","widths","seeds"):
            unique(profile[key])
        require(set(profile["graphs"]) <= set(EDGES), "不支持的图")
        for key in ("hidden","widths","seeds","d"):
            require(all(type(x) is int and x >= int(key != "seeds") for x in profile[key]),
                    f"错误的网格 {key}")
        require(min(profile["d"]) >= 4 and max(profile["d"]) <= 64, "训练 d 范围 4..64")
        for graph, d in product(profile["graphs"], profile["d"]):
            require(comb(2*d+2, len(EDGES[graph])) >= 10, "可用计数不足")


def jobs(cfg, stage, args):
    prof = cfg["profiles"][args.profile]
    axes = product(prof["graphs"], prof["d"], cfg["families"][stage],
                   prof["hidden"], cfg["modes"])
    for graph, d, family, hidden, mode in axes:
        if args.core and mode not in CORE:
            continue
        # 无压缩基准没有可调通信宽度。每个种子与配置只跑一次。
        for width, seed in product(([2*d+1] if mode == "full" else prof["widths"]), prof["seeds"]):
            run = dict(graph=graph, d=d, family=family, hidden=hidden, width=width, seed=seed, mode=mode)
            if all(getattr(args, k) in (None, run[k]) for k in AXES):
                yield run


def condition(run):
    return f"{run['graph']}_d{run['d']}_{run['family']}"


def job_id(run):
    return (f"{condition(run)}/h{run['hidden']}/{run['mode']}"
            f"_w{run['width']}_s{run['seed']}")
