# 简化组合模型：运行时内存状态版

本目录保留此前简化组合模型的原始网络、权重和配置。四日合并验证分数为 `0.35113349822549006`，相关系数为 `0.49589425025004086 / 0.37851890369828145 / 0.27679795413199487`。

推理入口只接收当前时刻的 `50 x 100` 原始行情帧。模型在进程内维护 `BookState`、事件历史、盘口状态、开盘状态、压力状态和各阶段的已发出预测。推理不读取 `competition_priors`、`day_*.npy`、`side_*.npy`、`rolling_*.npy` 或其他预测缓存。缓存只用于历史训练和离线重复实验的加速，不是模型推理输入。

## 官方评测

从仓库根目录执行：

```bash
python project/project/script/evaluate.py \
  --data project/project/data/public.parquet \
  --commit_dir project_restart/releases/causal_16d_best/versions/compact_runtime_no_cache_v1/commit \
  --date 16 17 18 19 --device cuda:0
```

输出应与 `validation.json` 的四日合并统计一致。`commit/` 是可直接交给赛题评测器的模型目录，包含 `network.py`、`base.py`、三个配置文件和三个权重文件。训练源码和历史训练产物不进入推理依赖，避免把中间预测误当成模型参数。

## 无缓存审计

下面的入口在加载评测器前安装文件访问审计。若模型尝试读取派生缓存、外部参数目录或预测 tape，会立即失败：

```bash
python audit_no_cache.py \
  --data project/project/data/public.parquet \
  --commit commit \
  --output cache_free_audit.json
```

审计只允许原始 parquet 和 `commit/` 内的模型文件。`cache_free_audit.json` 记录完整四日分数、访问到的模型文件和审计结果。

