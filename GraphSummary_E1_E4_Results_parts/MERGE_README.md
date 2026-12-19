# GraphSummary_E1_E4_Results.zip 分片合并说明

受 GitHub 单文件 100 MB 限制，完整结果归档 `GraphSummary_E1_E4_Results.zip`（`350.98 MiB`，含 336 个 `test.npz` 原始测试误差数据、全部 CSV/JSON、全部 PDF/PNG 图表、中文报告、源码及日志）按每片 `18 MiB` 切分为 20 个分片（`part_000`–`part_019`）。

## 合并与校验

- **Linux / macOS**:
  ```bash
  sha256sum -c parts_sha256.txt
  cat GraphSummary_E1_E4_Results.zip.part_* > GraphSummary_E1_E4_Results.zip
  sha256sum GraphSummary_E1_E4_Results.zip
  ```
- **Windows (CMD)**:
  ```cmd
  copy /b GraphSummary_E1_E4_Results.zip.part_* GraphSummary_E1_E4_Results.zip
  certutil -hashfile GraphSummary_E1_E4_Results.zip SHA256
  ```

合并后 SHA-256 应为：`f8d30b23597c5b109a425138e6aaebb44d41d2683c2cf1cacea06d35afa3bfce`。
