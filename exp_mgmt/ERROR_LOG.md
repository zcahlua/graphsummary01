# 异常与错误日志

## 2026-12-19T13:24:38Z | E3 单任务基准 `summarize_stage` 作用域错误

- **阶段**: `e3 --profile pilot --mode shared --width 4 --seed 0`（`task-112`）
- **现象**: 训练 5000 步及测试评估完成后，在 `gs/report.py:20` 报错 `UnboundLocalError: cannot access local variable 'condition' where it is not associated with a value`，退出码 `1`。
- **处置**: 按“明确代码错误允许自主修复”原则备份原文件至 `exp_mgmt/orig_gs_report.py`，归档修复前基准产物至 `exp_mgmt/pre_fix_pilot_bench/`，重命名循环变量 `condition` -> `cond`（见 `CODE_CHANGES.md`），通过全部 16 项 `unittest` 后重跑单任务基准验证。
