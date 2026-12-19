"""离线汇总。仅使用完成标记，部分网格不冒充完整扫描。"""
from collections import defaultdict
from statistics import mean, stdev
from .io_utils import write_csv, read_json, write_json, digest, verify_result
from .plan import job_id, condition

KEYS = ("graph", "d", "family", "hidden", "mode", "width")
METRICS = ("mean","median","p95","maximum","point_pass","worst_median","worst_p95","tuple_pass")


def summarize_stage(root, planned):
    rows, missing, groups = [], [], defaultdict(list)
    hashes = {}
    training = read_json(root/"manifest.json")["settings"]["training"]
    for run in planned:
        file = root/job_id(run)/"metrics.json"
        if not file.exists():
            missing.append(run)
            continue
        cache = root/condition(run)
        if cache not in hashes:
            hashes[cache] = digest(cache/"data.npz")
            if hashes[cache] != read_json(cache/"data.json")["sha256"]:
                raise ValueError(f"数据校验失败 {cache}")
        rec = verify_result(file.parent, run, hashes[cache], training)
        fields = {k: v for k, v in rec.items() if k not in ("metrics","run","training","hashes")}
        for scope, scores in rec["metrics"].items():
            row = {**run, "scope": scope, **fields, **scores}
            rows.append(row)
            groups[tuple(run[k] for k in KEYS)+(scope,)].append(row)
    planned_seeds = sorted({r["seed"] for r in planned})
    coverage = {"planned": len(planned), "completed": len(planned)-len(missing),
                "seeds": planned_seeds, "missing": missing}
    write_json(root/"coverage.json", coverage)
    print(f"{root}: 已完成 {coverage['completed']}/{len(planned)} 个训练任务")
    if not rows:
        return
    write_csv(root/"runs.csv", rows)
    summaries = []
    by_condition = defaultdict(dict)
    for key, entries in groups.items():
        if len({r["data_sha256"] for r in entries}) != 1:
            raise RuntimeError("同组种子使用了不同的数据")
        agg = dict(zip(KEYS+("scope",),key))
        agg.update(seeds=len(entries), complete_seeds=sorted(r["seed"] for r in entries)==planned_seeds,
                   threshold=entries[0]["threshold"], parameters=entries[0]["parameters"])
        for col in METRICS:
            vals = [r[col] for r in entries]
            agg[col+"_mean"] = mean(vals)
            agg[col+"_sd"] = stdev(vals) if len(vals)>1 else None
        # 严格口径要求每个种子的测试样本最大值均不过阈值。
        agg["all_seeds_pass"] = bool(agg["complete_seeds"] and
                                      all(r["maximum"] <= r["threshold"] for r in entries))
        summaries.append(agg)
        if agg["mode"] != "full":
            by_condition[key[:4]+(key[-1],)][key[4], key[5]] = agg
    write_csv(root/"summary.csv", summaries)
    ref = {(r["graph"], r["d"], r["family"], r["hidden"], r["width"], r["seed"], r["scope"]): r
           for r in rows if r["mode"] == "shared"}
    paired = []
    for r in rows:
        if r["mode"] in ("shared", "full"):
            continue
        baseline = ref.get(tuple(r[k] for k in ("graph","d","family","hidden","width","seed","scope")))
        if baseline is None:
            continue
        if baseline["data_sha256"] != r["data_sha256"]:
            raise ValueError("配对对照必须共用一份数据")
        paired.append({**{k: r[k] for k in KEYS+("seed","scope")},
                       **{k+"_minus_shared": r[k]-baseline[k] for k in METRICS}})
    if paired:
        write_csv(root/"paired.csv", paired)
    widths = []
    for condition, found in by_condition.items():
        grid = sorted({r["width"] for r in planned if r["mode"]!="full" and
                       tuple(r[k] for k in KEYS[:4])==condition[:4]})
        def minimum(mode):
            if not all((mode, w) in found and found[mode, w]["complete_seeds"] for w in grid):
                return "incomplete"
            return next((w for w in grid if found[mode, w]["all_seeds_pass"]), "unreached")
        for mode in sorted({m for m,w in found}):
            a,b = minimum("shared"), minimum(mode)
            saving = 1-b/a if isinstance(a,int) and isinstance(b,int) else None
            widths.append({**dict(zip(KEYS[:4]+("scope",),condition)),
                           "mode": mode, "shared_min": a, "mode_min": b, "saving": saving})
    if widths:
        write_csv(root/"widths.csv", widths)
