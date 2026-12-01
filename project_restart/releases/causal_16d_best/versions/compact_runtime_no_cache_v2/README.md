# 简化组合模型：运行时内存状态版 v2

本目录基于 v1 增加一个因果短期曲线读出层。四日合并验证分数为 `0.3522461721597652`，相关系数为 `0.49589425025124617 / 0.37981410913508634 / 0.2782461787379802`。相对正式 v1 的增益为 `0.0011126739342752`。

推理入口只接收当前时刻的 `50 x 100` 原始行情帧。模型在进程内维护 `BookState`、事件历史、盘口状态、开盘状态、压力状态和各阶段的已发出预测。推理不读取 `competition_priors`、`day_*.npy`、`side_*.npy`、`rolling_*.npy` 或其他预测缓存。

训练复现入口是根目录的 `train.sh`。它调用 `training/train.py`，从原始 `public.parquet` 读取单日数据，按顺序训练两个基础专家，在内存中回放日期 8–15，并调用 `training/fit_partial_curve.py` 重新拟合 v2 的因果读出系数。拟合只保留正规方程统计量，最终权重写入输出目录的 `model/partial_curve.npz`。整个过程不写入 `side_*`、`rolling_*` 或折内预测文件。Y3 阶段诊断单独位于 `training/y3_diagnostic.py`，避免把诊断流程和基础训练混在一起。

```bash
./train.sh /path/to/public.parquet ./training_output
```

`training_output/model/partial_curve.npz` 是可直接替换提交目录中同名文件的重新拟合权重，`partial_curve.json` 记录拟合用时和帧数。训练脚本加载的 `commit/` 权重属于基础模型参数，原始 parquet 是唯一训练数据来源。

训练所需的最小上游源码已经包含在 `training/source/`，也可以通过 `TRAINING_SOURCE=/path/to/src` 覆盖。训练输出和报告写入第二个参数指定的目录，不会污染源码目录或 `commit/`。

本版本复用 v1 的单 GPU 顺序训练流程，训练用时为事件 GRU 38.52 秒、盘口专家 69.02 秒，专家合计 107.72 秒，日期 8–15 内存回放 31.78 秒，流水线合计 139.50 秒。四日提交推理按日期 16、17、18、19 顺序独立启动，实测耗时分别为 143.93、150.06、156.10、158.77 秒，均低于赛题 180 秒上限。未四舍五入合并分数为 `0.3522461721597652`，详细统计在 `training_timing.json`、`inference_timing.json` 和 `cache_free_audit.json`。

## 官方评测

从仓库根目录执行：

```bash
python project/project/script/evaluate.py \
  --data project/project/data/public.parquet \
  --commit_dir project_restart/releases/causal_16d_best/versions/compact_runtime_no_cache_v2/commit \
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
