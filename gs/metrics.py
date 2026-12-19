"""按 (p,W) 及按 p 的最坏观测两种口径统计，所有相对误差以比例存储。"""
import numpy as np


def summarize(error, mask, threshold):
    sub = error[:, mask]
    if not sub.size or not np.isfinite(sub).all():
        raise ValueError("评估集合为空或存在非有限输出")
    worst = sub.max(axis=1)
    return dict(queries=int(mask.sum()), tuples=len(worst),
                mean=float(sub.mean()), median=float(np.median(sub)),
                p95=float(np.quantile(sub, .95)), maximum=float(worst.max()),
                point_pass=float(np.mean(sub <= threshold)),
                worst_median=float(np.median(worst)), worst_p95=float(np.quantile(worst, .95)),
                tuple_pass=float(np.mean(worst <= threshold)))


def evaluate(log_difference, data, threshold):
    # 直接在 log 域算相对误差，避免先对大 d 的 F 做低精度幂运算。
    with np.errstate(over="raise", invalid="raise"):
        errors = np.abs(np.expm1(log_difference))
    w = data["w"]
    skew = w.max(1) / w.sum(1)
    masks = {"all": np.ones(len(w), dtype=bool), "seen": data["seen"],
             "heldout": data["flags"] == 2, "skew_top10": skew >= np.quantile(skew, .90)}
    return errors, {name: summarize(errors, mask, threshold) for name, mask in masks.items()}
