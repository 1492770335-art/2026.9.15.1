# 简化组合模型：端到端无缓存修复版（v5_fixed）

本目录为独立完整的端到端无缓存修复版本（`compact_runtime_no_cache_v5_fixed`），不依赖或引用任何历史版本目录。本版修复了原 `v5` 在训练与推理中的全部不合规与工程问题，并在完全不依赖离线大教师或冻结旧权重的前提下，通过纯管线内 6 专家样本外共识自蒸馏与按日逆方差均衡加权，将纯从零重训得分提升至 `0.349847`：

- **端到端从零重训**：所有 6 组神经专家（`EventNet`、`BookNet`、`PressureNet`、`ScaleNet`、`SideNet`、`OpeningPanel` 3 种子）及多阶段因果读出/残差校正均从原始 `public.parquet`（日期 `0–15`）端到端训练产出，不依赖任何冻结 `.pth`/`.npz` 权重或离线 `0.3728` 教师，不回退引用上一版本目录，无未参与最终模型的旁路训练。
- **真正的时间滚动样本外拟合与管线内自蒸馏**：
  - `OpeningPanel` 恢复与原版一致的全量行级随机打乱配方（`batch_size=1024`、`lr=1e-4`、FP32），并在滚动折中严格使用早于验证日的训练切分（`0–7 -> 8–11`、`0–11 -> 12–15`）；其余 5 组专家使用 `0–7 -> 8–11`、`0–11 -> 12–13`、`0–13 -> 14–15` 滚动折。
  - 在内存中先基于 6 组样本外神经专家（含 `SideNet`）拟合留二日样本外低维共识目标（Stage 0），用于对高维 Stage 1（217 维线性读出）与 Stage 2（对称树）进行目标降噪；全部正则化、自蒸馏比例 `alpha`、市场/个股缩放配比及各阶段收缩系数均仅在训练期内切分（`8–11 -> 12–13` 与 `8–13 -> 14–15`）上针对真实标签 `y` 筛选，且仅对 100 维原始盘口列（`3:103`）施加额外惩罚，完整保留跨股滞后信号（`lags42/peer18`）。
- **单一 `state_dict` 权重封装**：彻底移除旁路文件 `commit/model/partial_curve.npz`，将 `PartialCurve` 参数全部注册为 PyTorch buffer（`pc_*`）写入 `Model_0.pth`、`Model_1.pth`、`Model_2.pth`（共 464 个张量，兼容 `weights_only=True`），并移除重复特征列与硬编码魔数常数。
- **三头共享计算提速一倍**：统一 `Model_0.json`、`Model_1.json`、`Model_2.json` 的 `weights_id`，每帧仅计算一次神经网络与因果状态；同时修复 `evaluate.sh` 路径、`train.sh` 同文件拷贝报错以及 `NaN` 帧校验边界问题。

## 训练入口

```bash
./train.sh /path/to/public.parquet ./training_output
```

如需指定 Python 环境与设备：

```bash
PYTHON_BIN=/path/to/python TRAINING_DEVICE=cuda:0 ./train.sh /path/to/public.parquet ./training_output
```

训练仅读取原始 parquet（日期 `0–15`），全部滚动预测与统计量保存在进程内存中，完成后将最终权重与配置写入 `commit/model/Model_0..2.pth` 与 `commit/conf/Model_0..2.json`。

## 评测与审计入口

```bash
./evaluate.sh /path/to/public.parquet
```

或从仓库根目录直接运行官方评测程序：

```bash
python project/project/script/evaluate.py \
  --data project/project/data/public.parquet \
  --commit_dir project_restart/releases/causal_16d_best/versions/compact_runtime_no_cache_v5_fixed/commit \
  --date 16 17 18 19 --device cuda:0
```

无缓存与无旁路 `.npz` 审计：

```bash
python audit_no_cache.py \
  --data /path/to/public.parquet \
  --commit commit \
  --output cache_free_audit.json
```

## 验证切分、分数与推理耗时

- **训练/验证切分**：前 16 天训练（日期 `0–15`，滚动读出使用日期 `8–15`），后 4 天全量逐帧回放验证（日期 `16–19`，共 `936,250` 行）。
- **四日合并验证分（未四舍五入）**：`0.34984734593589584`（官方四舍五入 `0.3498`）
  - 相关系数：`corr0 = 0.4949773217186914` / `corr1 = 0.3795400956138021` / `corr2 = 0.27397970581603387`
  - 逐日得分：日期 16 `0.390165`、日期 17 `0.307313`、日期 18 `0.335111`、日期 19 `0.361215`
  - 较已有从零原始数据重训基线 `raw_feature_readout_v7`（`0.3152`）提升 `+0.0346`，已非常接近带离线 `0.3728` 教师蒸馏的 `v1`（`0.35113`）。
  - 本版不含离线 `0.3728` 教师蒸馏及样本内 `partial_curve` 后处理，作为独立完整的纯原始数据从零训练修复版发布至 `release/causal-16d-best` 分支。
- **单日逐帧冷重载耗时（RTX 3050 Ti Laptop，含权重加载与 parquet 读取）**：
  - 日期 16：`81.78s`、日期 17：`81.57s`、日期 18：`82.09s`、日期 19：`82.41s`
  - 平均 `81.96s`，最大 `82.41s`（远低于 `180s` 限制，较原 `v5` 的 `162.9s` 提速近 2 倍）。
- **无缓存与无旁路权重审计**：`cache_free_audit.json` 已通过，推理仅访问原始 parquet 及 `commit/` 下源码、`conf/Model_*.json` 和 `model/Model_*.pth`。
