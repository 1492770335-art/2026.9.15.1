# 事件时钟与跨期限多专家组合模型（v5_fixed 端到端重训版）

模型接收当前时刻 50 只股票的 100 维行情特征，全部在线状态仅保存在进程内有限长度缓冲区中，交易日切换时通过 `reset()` 清空。三个目标头（`Model_0`、`Model_1`、`Model_2`）使用相同的 `weights_id`，每帧共享一次神经网络与因果状态计算，并分别返回对应目标的 `[50, 1]` 预测张量。

## 模型结构

1. **六组神经专家**：事件时钟 GRU（`EventNet`）、跨股票注意力盘口专家（`BookNet`）、对称盘口压力网络（`PressureNet`）、多尺度共享条形 GRU（`ScaleNet`）、买卖盘双边分布专家（`SideNet`）以及三种子开盘专家面板（`OpeningPanel`：4 支市场 GRU + `PeerTCN` + `PeerLRU`）。
2. **多阶段因果读出与残差校正**：217 维线性市场/个股读出、160 棵深度 5 对称树 Y3 残差、双边开盘频谱校准与融合（`CalibratedSide`）、买卖盘分布特征读出（`side_law`）、到期技能反馈（`matured_skill`）、20 步周期盘口响应（`book_cycle`）、跨股 20 步结算误差（`peer_settlement`）以及因果短期限状态读出（`PartialCurve`）。
3. **单一 `state_dict` 权重封装**：全部神经网络参数与所有读出/树/状态交互系数（含 `pc_*` 缓冲区）均直接保存在 `commit/model/Model_i.pth` 中，不依赖外部 `.npz` 旁路文件或特征缓存。

## 训练方法

所有训练仅使用公开数据日期 `0–15`（日期 `16–19` 严格留作最终验证）。
- 通过时间滚动折（`0–7 -> 8–11`、`0–11 -> 12–13`、`0–13 -> 14–15`）在内存中生成严格样本外的 8–15 日滚动预测。
- 在 8–15 日滚动预测上顺序拟合各阶段读出与残差校正，所有正则化与收缩系数仅在训练期内切分（`8–11 -> 12–13` 与 `8–13 -> 14–15`）上筛选。
- 使用日期 `0–15` 全量训练最终部署的六组神经专家并打包全部参数到 `Model_0.pth`、`Model_1.pth`、`Model_2.pth`。

## 依赖与评测

模型推理仅依赖 `torch` 与 `numpy`；官方评测程序另需 `polars` 与 `tqdm`。在仓库根目录运行：

```bash
python project/project/script/evaluate.py \
  --commit_dir project_restart/releases/causal_16d_best/versions/compact_runtime_no_cache_v5_fixed/commit \
  --data project/project/data/public.parquet \
  --date 16 17 18 19 --device cuda:0
```
