# 运行环境记录

- **主机名**: `lhu-supgpu02`
- **操作系统**: `Ubuntu 24.04.3 LTS` (`Linux 6.8.0-149-generic x86_64`)
- **CPU**: `Intel(R) Xeon(R) Gold 6330 CPU @ 2.00GHz`（112 逻辑核）
- **系统内存**: `128,483 MiB` 总计（启动前可用约 `113,232 MiB`）
- **磁盘空间**: `/home/data` 挂载点可用 `11 TiB`
- **Python 环境**: 复用服务器现有 `gnn270`（`/home/chenrq/miniforge3/envs/gnn270/bin/python`，未创建 `.venv`、未重装依赖）
  - `Python`: `3.12.13`
  - `PyTorch`: `2.7.0+cu128`（CUDA `12.8`，支持 `sm_120`）
  - `NumPy`: `2.4.2`
  - `Matplotlib`: `3.10.8`
- **GPU 与驱动**:
  - `NVIDIA Driver`: `595.84`（CUDA Runtime/Driver `13.2`）
  - **分配物理卡**: `CUDA_VISIBLE_DEVICES=1`（物理卡 1，`NVIDIA GeForce RTX 5090`，Compute Capability `12.0`，显存 `32,607 MiB`，启动前空闲 `32,110 MiB`，UUID `eae979bf-7245-472f-2849-985277476d34`）
  - 卡 0 为他人占用进程（PID `3516129`），本实验不干扰其他卡或进程。
- **完整性校验**: `sha256sum -c SHA256SUMS` 全部 22 项通过（`OK`）。
- **自测结果**: `python -B -m unittest discover -s tests -v` 全部 16 项通过（`1.358s`）。
