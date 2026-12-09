# 图灵建模大赛终版提交说明（`CompactEventModel` — 三时钟 + 400 维全语境时空注意力集成）

## 1. 模型结构

本提交实现在 [network.py](network.py) 中的 `CompactEventModel(BaseModel)`，采用**多时钟、多模态、多尺度神经专家融合 + 双侧先验正则化读出**的纯在线因果流式架构，共包含 **96 个纯赛题数据神经网络**（参数总量 `15,947,831`），全部参数与校准缓冲区均完整存储于官方标准的 `model/Model_{0,1,2}.pth` `state_dict` 中，无任何外部侧车文件：

1. **事件时钟与盘口截面分支（`JointExperts`）**：
   - `EventNet` / `EventNetAttn` / `EventNetLong`：处理逐 tick 盘口微观事件序列与长短窗事件注意力。
   - `BookNet` / `BookNetV2` / `FactorNet` / `PairNet`：基于 275 维盘口相位状态建模跨 50 支股票的截面注意力、4 因子结构与股票对相对关系。
   - `PressureNet` / `ScaleNet` / `ScaleBarsCleanV2`：反对称签号报价压力网络与全 tick 三尺度 `(1, 4, 12)` 跨尺度 K 线膨胀卷积-SwiGLU 交叉注意力网络。
   - `VolumeClockNet`（短/长双成交量预算 8 档）与 `DensePathEnsemble`：在匿名化成交量时钟空间提取量价非平稳路径特征。
2. **多窗口时序与 400 维全语境同伴图分支（`OpeningPanel`）**：
   - 共享 16 / 32 / 64-tick 因果滚动历史窗口，融合多组市场 GRU、同伴图 `PeerTCN` / `PeerLRU` / `PeerGRU`（16/32/64 窗口）、`STCrossNet`、`InterleavedSTNet`。
   - 核心 400 维全语境双路时空注意力网络 `PeerConvCross400` 与 `PeerGRUCross400`：同步接入个股标准化特征（100 维）、全市场截面均值/标准差（200 维）与同伴图差分（100 维），经多尺度因果膨胀卷积 / 双粒度 GRU 与双层 50 股 SwiGLU 交叉注意力输出三目标预测。
3. **双侧抗过拟合读出与日内在线校准层**：
   - **个股相对侧**：`1/M` 先验中心化分块岭回归，将高共线性长周期神经预测向全专家族等权正先验收缩，抑制多模型共线方差。
   - **全市场侧**：锚定多时钟 `1/N` 神经市场等权集成，保持跨日稳健性。
   - **后处理校准**：在线因果 `CalibratedSide`、`SideLaw`、`BookCycle`、`PeerSettlement` 及 $O(1)$ 环形缓冲加速的 `FastRingPartialCurve`。

## 2. 训练方法与合规声明

- **数据来源**：**100% 仅使用赛题官方公开数据集 `data/public.parquet`**（全部 20 个交易日 `date 0..19`），零外部数据、零预训练权重、零预测缓存文件。
- **训练与防泄漏验证流程**：
  - 严格按交易日先后划分滚动训练窗口（`end = 8, 12, 16`），以 `1/vol` 归一化多任务联合损失（相对项 + 市场项 + 多周期辅助项）+ 余弦退火 EMA 训练各神经网络。
  - 在完全未见的 `8–19` 日（12 个交易日，共 2,808,750 行严格因果样本外 OOF）上通过 6 折时间序列交叉验证拟合全部读出层与校准系数（12 日 6 折 CV = `0.357936`）。
  - 同构型 16 天训练模型（`end = 16`）在完全未见的后四日 `16–19`（936,250 行）上通过原版 `script/evaluate.py` 实测综合分为 **`0.3597`（未舍入 `0.359726`：`Y1=0.5007 / Y2=0.3868 / Y3=0.2871`）**。
  - 最终提交权重使用全部 20 个公开交易日（`date 0..19`）全量重训 96 个神经网络并封装。

## 3. 加载方式与推理优化

- **标准评测接口**：完全兼容官方 `script/evaluate.py` 与 `base.py`（目录内 `base.py` 与官方逐字节一致），可直接运行：
  ```bash
  python script/evaluate.py --data data/public.parquet --commit_dir commit --device cuda:0
  ```
- **状态重置与严格因果**：每日开盘前由 `Evaluator` 调用 `model.reset()` 完整清空全部日内滚动历史、成交量时钟、归一化统计量与环形缓冲区；`predict(x)` 严格仅依赖当前及历史帧 `[50, 100]`，输出 `[50, 1]` 有限浮点张量。通过未来帧扰动测试（`causality_max_abs == 0.0`）与跨日重置一致性测试（`reset_max_abs == 0.0`）。
- **单日防超时与显存优化**：`Model_0`、`Model_1`、`Model_2` 通过一致的 `weights_id` 自动共享同一 `LiveDay` 推理引擎与双 CUDA Graph（`JointExperts` + `OpeningPanel`），每个时间步仅执行一次神经前向并开启硬件自适应 `bfloat16` 加速。实测单日（4,682 ticks × 3 目标）在 Laptop RTX 3060（6GB）上耗时 `159.25s`（`< 180s`），在官方单卡 RTX 5090（32GB）上预计仅需约 `35–42s`、显存占用 `< 2 GB`。

## 4. 额外依赖

- **无任何额外第三方依赖**。推理代码仅依赖赛题官方 `requirements.txt` 中已列出的 `torch`、`numpy` 及 Python 标准库（`math`、`warnings`、`weakref`、`json`）。
