# GraphSummary E1-E4 实验进度记录

- **开始时间 (UTC)**: 2026-12-19T13:22:30Z
- **完成时间 (UTC)**: 2026-12-19T19:47:29Z（报告、Figure 1–9 与打包完成于 `2026-12-19T20:03Z`）
- **当前阶段**: **ALL_DONE**
- **物理 GPU**: `CUDA_VISIBLE_DEVICES=1` (NVIDIA GeForce RTX 5090, 32607 MiB)
- **峰值显存**: E3 `102.55 MiB` allocated (`120.0 MiB` reserved)；E4 `114.52 MiB` allocated (`132.0 MiB` reserved)

| 阶段 | 计划单元/任务数 | 已完成 | 状态 | 备注 |
| --- | ---: | ---: | --- | --- |
| 环境检查与自测 | 16 tests | 16 | DONE | `gnn270` + RTX 5090 卡 1 预检通过 |
| E1 (CPU) | 16 | 16 | DONE | `minimax.csv` / `min_bits.csv` 已生成 |
| E2 (CPU) | 64 | 64 | DONE | `ratios.csv` / `summary.csv` / `matched.csv` 已生成 |
| E3 Pilot (全 6 模型) | 48 | 48 | DONE | 累计训练+验证 `3201.11 s` |
| E4 Pilot (全 6 模型) | 288 | 288 | DONE | 累计训练+验证 `19228.67 s` |
| 汇总与绘图 | 34+9 组图 | 全部 | DONE | 原包图 + 论文候选 Figure 1–9 (PDF+PNG) |
| 报告与打包 | 1 + 1 | 全部 | DONE | `FINAL_EXPERIMENT_REPORT.md` + `GraphSummary_E1_E4_Results.zip` |
