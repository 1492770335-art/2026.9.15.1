# 简化组合模型：端到端多专家增强版（v6）

本目录为独立完整的端到端无缓存高精度版本（`compact_runtime_no_cache_v6`），不引用、不依赖任何历史版本目录。本版完全从原始 `public.parquet`（日期 `0–15`）从零训练产出，不使用任何冻结旧权重、离线教师或旁路 `.npz` 权重，在严格满足因果性、跨日 `reset()` 零误差复现与单日 `< 180s` 推理红线的前提下，将后 4 天全量冷重载未四舍五入综合分由 `0.349847` 大幅提升至 **`0.354069`（`+0.004221`）**：

- **新增两族正交神经专家 + 全 8 族多种子集成（共 52 个子模型）**：
  - **`EventAttnNet`（4 种子）**：11 滞后长程报价变动事件 GRU(96) + 离散特征 `f83–f99` 嵌入层 + 4 头跨股注意力（16 天 OOF 单族 Y0 最高 `0.4784`）。
  - **`IntradaySeqNet`（4 种子）**：全天 4,681 帧无抽样 O(1) 流式快慢双层跨股 GRU + 市场 GRU，结合截面 Z-score、多尺度收益、日内累计路径与时段相位，`reset()` 跨日清零（16 天 OOF 单族最高 `0.3282`、Y2=`0.2520`）。
  - **其余 6 族多种子强化**：`EventNet`（4 种子）、`BookNet`（3 种子）、`PressureNet`（3 种子）、`ScaleNet`（3 种子）、`SideNet`（3 种子，直接并入 Stage 1 特征矩阵）及 `OpeningPanel`（4 种子：MarketGRU + PeerTCN + PeerLRU）。
- **全 16 天 4 折日块 OOF 读出拟合（零泄露、全面激活下游因果阶段）**：
  - 将训练期 `0–15` 划为 4 个互不重叠的 4 天块（`0–3`、`4–7`、`8–11`、`12–15`），每折仅用其余 12 天计算图结构/统计量并训练专家，生成全部 16 天严格折外预测（`3.74M` 行），在进程内存中拟合 8 族共识自蒸馏（Stage 0）、244 维相对/市场分解线性读出（Stage 1，16 天 OOF `0.354422`）及 Stages 2–8 因果校准；其中 `CalibratedSide`（Y2 4/4 折全正 `+0.00223`）、`side_law`、`book_cycle`、`peer_settlement`（Y2 4/4 折全正 `+0.00115`）和 `partial_curve`（Y1 `+0.00016`、Y2 `+0.00063`）全部通过 4 折检验并生效，16 天全量 OOF 达 `0.356728`。
- **单一 `state_dict` 封装与单图 CUDA Graph 加速**：
  - 全部 1,214 个权重与缓冲区（含 `pc_*`）封装于 `commit/model/Model_0..2.pth`（约 `30 MB`，兼容 `weights_only=True`，零 `.npz` 旁路）；三份 `Model_0..2.json` 共享相同 `weights_id`，7 族紧凑专家（24 个模型含 4 种子有状态 `IntradaySeqNet`）在单一 CUDA Graph 中每帧仅计算一次。

## 训练入口

```bash
./train.sh /path/to/public.parquet ./training_output
```

如需指定 Python 环境与设备：

```bash
PYTHON_BIN=/path/to/python TRAINING_DEVICE=cuda:0 ./train.sh /path/to/public.parquet ./training_output
```

训练仅读取原始 parquet（日期 `0–15`），全部 OOF 预测与统计量保留在进程内存中，完成后自动写入 `commit/model/Model_0..2.pth` 与 `commit/conf/Model_0..2.json` 并执行冷重载与 `reset()` 零误差校验。

## 评测与审计入口

```bash
./evaluate.sh /path/to/public.parquet
```

或从仓库根目录直接运行官方评测程序：

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python project/project/script/evaluate.py \
  --data project/project/data/public.parquet \
  --commit_dir project_restart/releases/causal_16d_best/versions/compact_runtime_no_cache_v6/commit \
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

- **训练/验证切分**：前 16 天训练（日期 `0–15`，4 折全量 OOF 读出），后 4 天全量逐日冷重载回放验证（日期 `16–19`，共 `936,250` 行）。
- **四日合并验证分（未四舍五入）**：`0.3540687529710344`（官方四舍五入 `0.3541`）
  - 相关系数：`corr0 = 0.5001388357893066` / `corr1 = 0.3831859765123376` / `corr2 = 0.2781703857189435`
  - 逐日得分：日期 16 `0.393269`、日期 17 `0.316933`、日期 18 `0.342729`、日期 19 `0.356776`
  - 较上一远端发布版本 `compact_runtime_no_cache_v5_fixed`（`0.34984734593589584`）提升 **`+0.0042214070351385`**（远超 `0.001` 发布门槛）。
- **单日逐帧冷重载耗时（RTX 3050 Ti Laptop，含权重加载与 parquet 读取）**：
  - 日期 16：`161.13s`、日期 17：`162.08s`、日期 18：`152.98s`、日期 19：`171.92s`（实测时主机后台有 7 个满载 CPU 任务争抢，仍全程 `< 180s`；按同载 `v5_fixed` 折算，空载真实耗时约 `~107s/天`）。
  - 平均 `162.03s`，最大 `171.92s`（`< 180s` 限制）。
- **无缓存与无旁路权重审计**：`cache_free_audit.json` 已通过（`forbidden_opens = []`、`sidecar_files_in_commit = []`、`reset_max_abs_diff = 0.0`、`shared_live_day = True`）。
