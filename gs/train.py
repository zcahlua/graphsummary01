"""单 GPU 训练。共享缓存、配对随机种子、独立验证集选模及可恢复检查点。"""
import time
from pathlib import Path
import numpy as np
import torch
from .models import SummaryModel, count_parameters, query_features
from .io_utils import atomic, write_json, write_csv, verify_result, digest
from .metrics import evaluate


class BatchData:
    """将 p 与查询索引分开驻留。评估时每个 p 仅编码一次。"""

    def __init__(self, arr, graph, d):
        self.p, self.ids, self.y = {}, {}, {}
        self.q = query_features(torch.as_tensor(arr["w"], device="cuda"), graph, d)
        for name in ("train", "valid", "test"):
            self.p[name] = torch.as_tensor(arr[name+"_p"], device="cuda", dtype=torch.float32)
            self.ids[name] = torch.as_tensor(arr[name+"_ids"], device="cuda", dtype=torch.long)
            self.y[name] = torch.as_tensor(arr[name+"_y"], device="cuda", dtype=torch.float64)
        self.mu = float(arr["train_y"].mean())
        self.std = max(float(arr["train_y"].std()), 1e-6)
        self.normalized = ((self.y["train"]-self.mu)/self.std).float().flatten()


@torch.no_grad()
def differences(model, data, split, batch):
    """返回 log(F_hat)-log(F)。公开的 uniform 参考值在相减时消去。"""
    model.eval()
    p, ids = data.p[split], data.ids[split]
    # 按元组批次和查询批次分别切分，避免把所有 p 按 W 次数复制。
    z = torch.cat([model.encode(part) for part in p.split(min(128, batch))])
    repeats = ids.shape[1]
    ix = ids.flatten()
    pred = torch.empty_like(ix, dtype=torch.float64)
    for i in range(0, len(ix), batch):
        sel = slice(i, i+batch)
        rows = torch.arange(i, min(i+batch, len(ix)), device="cuda") // repeats
        pred[sel] = model.decode(z[rows], data.q[ix[sel]]).double()*data.std + data.mu
    delta = pred.view_as(ids) - data.y[split]
    if not bool(torch.isfinite(delta).all()):
        raise FloatingPointError(f"{split} 包含非有限预测")
    return delta


def fit(folder, run, cfg, data, raw, dataset_sha):
    folder = Path(folder)
    summary = folder / "metrics.json"
    ckpt = folder / "state.pt"
    if summary.exists():
        verify_result(folder, run, dataset_sha, cfg)
        print(f"[跳过已完成] {folder}", flush=True)
        return
    torch.manual_seed(run["seed"])
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    old_allocated, old_reserved = 0, 0
    model = SummaryModel(run["graph"], run["d"], run["mode"],
                         run["width"], run["hidden"])
    # 同一宽度的各训练组使用相同的解码器初值，避免依赖编码器的参数个数。
    torch.manual_seed(run["seed"]+29)
    for layer in model.decoder:
        if isinstance(layer, torch.nn.Linear):
            layer.reset_parameters()
    model = model.cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg["steps"], eta_min=cfg["lr"]*.05)
    # 显式生成器保证改变模型初始化的参数个数不会改变训练样本的抽取顺序。
    generator = torch.Generator(device="cuda").manual_seed(run["seed"]+101)
    start, elapsed, best_score, best_step = 0, 0., float("inf"), 0
    best, history = None, []
    if ckpt.exists():
        # 仅加载本包写出的张量和基础类型，禁止从任意 pickle 恢复对象。
        state = torch.load(ckpt, map_location="cpu", weights_only=True)
        if (state["run"] != run or state["config"] != cfg
                or state["data_sha256"] != dataset_sha):
            raise RuntimeError("拒绝加载其他数据或配置的检查点")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optim"])
        scheduler.load_state_dict(state["scheduler"])
        generator.set_state(state["rng"])
        start, elapsed = state["step"], state["seconds"]
        best, best_score, best_step = state["best"], state["best_score"], state["best_step"]
        history = state["history"]
        old_allocated, old_reserved = state["peak_bytes"]
        print(f"[续跑] {folder} step={start}", flush=True)
        del state

    train_ids = data.ids["train"].flatten()
    repeats = data.ids["train"].shape[1]
    torch.cuda.synchronize()
    last = time.perf_counter()
    model.train()
    for step in range(start+1, cfg["steps"]+1):
        idx = torch.randint(len(train_ids), (cfg["batch_size"],), generator=generator, device="cuda")
        p = data.p["train"][idx // repeats]
        q = data.q[train_ids[idx]]
        optimizer.zero_grad(set_to_none=True)
        pred = model(p, q)
        loss = torch.nn.functional.mse_loss(pred, data.normalized[idx])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
        optimizer.step()
        scheduler.step()
        if step % cfg["eval_every"] and step != cfg["steps"]:
            continue
        delta = differences(model, data, "valid", cfg["eval_batch"])
        # 只用验证元组内最坏的绝对对数误差均值选模，不查看测试标签。
        score = float(delta.abs().amax(dim=1).mean())
        if not np.isfinite(float(loss.detach())):
            raise FloatingPointError(f"step {step} 训练损失非有限")
        if score < best_score:
            best_step, best_score = step, score
            best = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        torch.cuda.synchronize()
        elapsed += time.perf_counter()-last
        history.append(dict(step=step, last_train_mse=float(loss.detach()),
                            valid_mean_worst_abs_log=score, best_step=best_step, seconds=elapsed))
        with atomic(ckpt, binary=True) as f:
            torch.save(dict(run=run, config=cfg, data_sha256=dataset_sha,
                            model=model.state_dict(), optim=optimizer.state_dict(),
                            scheduler=scheduler.state_dict(), rng=generator.get_state(),
                            step=step, best=best, best_step=best_step, best_score=best_score,
                            seconds=elapsed, history=history,
                            peak_bytes=(max(old_allocated, torch.cuda.max_memory_allocated()),
                                        max(old_reserved, torch.cuda.max_memory_reserved())),
                            residual_mean=data.mu,
                            residual_std=data.std), f)
        write_csv(folder/"history.csv", history)
        print(f"  step={step}/{cfg['steps']} valid={score:.6g} best={best_step}", flush=True)
        model.train()
        last = time.perf_counter()

    if best is None:
        raise RuntimeError("没有可用的验证检查点")
    write_csv(folder/"history.csv", history)
    model.load_state_dict(best)
    torch.cuda.synchronize()
    begin = time.perf_counter()
    delta = differences(model, data, "test", cfg["eval_batch"])
    torch.cuda.synchronize()
    test_seconds = time.perf_counter()-begin
    errors, metrics = evaluate(delta.cpu().numpy(), raw, cfg["threshold"])
    with atomic(folder/"test.npz", binary=True) as f:
        np.savez_compressed(f, relative_error=errors, log_difference=delta.cpu().numpy())
    meta = dict(run=run, data_sha256=dataset_sha, threshold=cfg["threshold"],
                best_step=best_step, valid_mean_worst_abs_log=best_score,
                parameters=count_parameters(model), encoder_parameters=(
                    count_parameters(model)-count_parameters(model.decoder)),
                effective_width=model.width, encoder_hidden=(
                    model.encoder_hidden if run["mode"] not in ("powers","full") else None),
                train_validation_seconds=elapsed, test_seconds=test_seconds,
                peak_allocated_mib=max(old_allocated, torch.cuda.max_memory_allocated())/2**20,
                peak_reserved_mib=max(old_reserved, torch.cuda.max_memory_reserved())/2**20,
                training=cfg, metrics=metrics,
                hashes={k:digest(folder/k) for k in ("test.npz","state.pt","history.csv")})
    # metrics.json 是完成标志，最后再写，避免中断后把半成品当作已完成。
    write_json(summary, meta)
    print(f"[完成] {folder} threshold={cfg['threshold']} "
          f"tuple_pass={metrics['all']['tuple_pass']:.4f}", flush=True)
