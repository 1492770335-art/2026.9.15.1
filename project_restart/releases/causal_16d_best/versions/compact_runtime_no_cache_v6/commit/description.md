# 简化组合模型：端到端多专家增强版（v6）

## 模型架构

`CompactEventModel` 将 8 族完全因果的神经专家（含多种子集成）与多阶段日内因果读出统一封装于单一 PyTorch `state_dict`：

1. **事件时序与离散嵌入跨股专家**：
   - `EventNet`（4 种子）：10 滞后报价变动事件 GRU + 4 因子跨股组合。
   - `EventAttnNet`（4 种子）：11 滞后长程事件 GRU(96) + 离散特征 `f83–f99` 嵌入层 + 4 头跨股注意力。
2. **全天无抽样 O(1) 流式快慢循环专家**：
   - `IntradaySeqNet`（4 种子）：在日内全部时间步连续维护个股快/慢双层 GRU 与市场 GRU 状态，结合截面 Z-score、多尺度收益与跨股注意力，`reset()` 跨日清零。
3. **盘口、压力、多尺度柱状图、买卖侧与开盘序列专家**：
   - `BookNet`（3 种子）、`PressureNet`（3 种子）、`ScaleNet`（3 种子）、`SideNet`（3 种子）及 `OpeningPanel`（4 种子：MarketGRU + PeerTCN + PeerLRU）。
4. **多阶段因果读出（16 天 4 折全量 OOF 拟合）**：
   - Stage 1 相对/市场分解 244 维线性读出（直接融合全部 8 族神经专家）、Stage 2 对称 Y3 决策树、Stage 3–7 日内误差校准/周期/同行结算、Stage 8 嵌入 `state_dict` 的 `PartialCurve`（`pc_*` buffer，无任何旁路 `.npz` 文件）。

## 训练方法与合规说明

- 全部专家与读出均从原始 `public.parquet`（日期 `0–15`）端到端从零训练产出，仅使用进程内存，不依赖任何历史权重、离线教师或磁盘缓存。
- 推理阶段全部 7 族紧凑专家（18 个子模型）在单一 CUDA Graph 中执行，三份 `Model_0..2.json` 共享相同 `weights_id`，每帧仅计算一次并严格满足 `weights_only=True` 加载及跨日 `reset()` 可复现。
- 依赖：`torch`、`numpy`、`polars`、`tqdm`。

## 评测入口

```bash
python project/project/script/evaluate.py \
  --data project/project/data/public.parquet \
  --commit_dir project_restart/releases/causal_16d_best/versions/compact_runtime_no_cache_v6/commit \
  --date 16 17 18 19 --device cuda:0
```
